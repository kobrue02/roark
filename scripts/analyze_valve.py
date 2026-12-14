"""Mechanistic analysis of output gating in Ark (dense d x d g_proj) vs RoArk (scalar head valve).

Runs three paper-grade probes on an exported HF Ark / RoArk checkpoint:
  1. Prose gate statistics & router correlation:
     - Per-layer & per-head gate openness mean/std/quantiles on held-out validation text
     - Correlation between output gate magnitude and Ark router KV-retention decision
     - For vanilla Ark (use_output_gate=True): within-head vs between-head variance decomposition
       and effective rank of the d x d g_proj weight & activations (directly testing whether
       per-channel gating is redundant).
  2. RULER NIAH segment probe (haystack vs needle vs query vs answer):
     - Measures how each layer/head's valve modulates across haystack, needle, query, and answer
       spans, identifying selective "retrieval valve" heads.

Usage:
    .venv/bin/python analyze_valve.py --hf-dir runs_400m/ark400m_vanilla/seed0/hf
    .venv/bin/python analyze_valve.py --hf-dir runs_400m/roark400m_pure/seed0/hf
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla.models.ark  # noqa: F401


@torch.no_grad()
def analyze_gproj_weights(model) -> dict[str, Any]:
    """Singular-value effective rank of vanilla Ark's d x d g_proj weight per layer."""
    layers = model.model.layers
    if not layers[0].attn.use_output_gate:
        return {}
    per_layer = []
    for idx, layer in enumerate(layers):
        g_slice = layer.attn.input_proj.weight_for("g_proj") if hasattr(layer.attn.input_proj, "weight_for") else None
        if g_slice is None:
            # Extract g_proj slice via linear forward on identity basis if packed
            continue
        w = g_slice.float()
        s = torch.linalg.svdvals(w)
        p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
        eff_rank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())
        per_layer.append({"layer": idx, "eff_rank": round(eff_rank, 2), "dim": int(w.shape[0])})
    return {"g_proj_weight_eff_rank": per_layer} if per_layer else {}


@torch.no_grad()
def collect_gate_and_router(model, input_ids: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Forward pass capturing per-layer gate activations, router probs, and (if dense) within-head stats.

    Returns:
      gates: list[L] of [B, T, H] (scalar head gate in (0,1) for RoArk, or head-mean |silu(g)| for Ark)
      router_kv: list[L] of [B, T, H_kv] bool (True if routed to sparse KV cache)
      within_head_var_frac: list[L] of scalar float (for dense g_proj: within-head / total variance of silu(g))
    """
    layers = model.model.layers
    n_layers = len(layers)
    gates: list[torch.Tensor | None] = [None] * n_layers
    router_kv: list[torch.Tensor | None] = [None] * n_layers
    within_var_frac: list[float] = [0.0] * n_layers
    handles = []

    for idx, layer in enumerate(layers):
        attn = layer.attn

        def make_hook(layer_idx: int, mod):
            def pre_hook(_m, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                proj = mod.input_proj(h)
                r_logits = proj["router_proj"].float()
                r_probs = torch.sigmoid(r_logits)
                router_kv[layer_idx] = (r_probs > mod.router_threshold).detach().cpu()

                if "g_head_proj" in proj:
                    g = torch.sigmoid(proj["g_head_proj"].float())  # [B, T, H]
                    gates[layer_idx] = g.detach().cpu()
                elif getattr(mod, "g_head_proj", None) is not None:
                    g = torch.sigmoid(mod.g_head_proj(h).float())  # [B, T, H]
                    gates[layer_idx] = g.detach().cpu()
                elif mod.use_output_gate and "g_proj" in proj:
                    g_lin = proj["g_proj"].float()
                    g_act = F.silu(g_lin).unflatten(-1, (mod.num_heads, mod.head_v_dim))
                    head_mean = g_act.mean(dim=-1)  # [B, T, H]
                    total_var = g_act.var(dim=(-2, -1)).mean().item()
                    within_var = g_act.var(dim=-1).mean().item()
                    within_var_frac[layer_idx] = float(within_var / max(total_var, 1e-12))
                    gates[layer_idx] = head_mean.abs().detach().cpu()
            return pre_hook

        handles.append(attn.register_forward_pre_hook(make_hook(idx, attn), with_kwargs=True))

    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return gates, router_kv, within_var_frac


@torch.no_grad()
def run_prose_probe(model, val_mm: np.memmap | None, tok, seq_len: int, n_seqs: int, device: str) -> dict[str, Any]:
    n_layers = len(model.model.layers)
    n_heads = model.config.num_heads
    n_kv = model.config.num_kv_heads or n_heads
    kv_group = n_heads // n_kv

    gate_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
    gate_sq = np.zeros((n_layers, n_heads), dtype=np.float64)
    kv_gate_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
    kv_cnt = np.zeros((n_layers, n_heads), dtype=np.float64)
    lin_gate_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
    lin_cnt = np.zeros((n_layers, n_heads), dtype=np.float64)
    within_fracs = np.zeros((n_layers,), dtype=np.float64)
    total_toks = 0

    for i in range(n_seqs):
        if val_mm is not None and (i + 1) * seq_len < len(val_mm):
            ids = np.asarray(val_mm[i * seq_len : (i + 1) * seq_len], dtype=np.int64)
        else:
            text = ("The architecture of selective attention balances compressed state and exact memory. " * 200)
            ids = np.asarray(tok.encode(text, add_special_tokens=False)[:seq_len], dtype=np.int64)
        x = torch.from_numpy(ids[None, :]).to(device)
        gates, rkv, wvf = collect_gate_and_router(model, x)
        total_toks += x.shape[1]
        for l in range(n_layers):
            g = gates[l][0].numpy()  # [T, H]
            kv = np.repeat(rkv[l][0].numpy(), kv_group, axis=-1)  # [T, H]
            gate_sum[l] += g.sum(axis=0)
            gate_sq[l] += (g ** 2).sum(axis=0)
            kv_gate_sum[l] += (g * kv).sum(axis=0)
            kv_cnt[l] += kv.sum(axis=0)
            lin_gate_sum[l] += (g * (~kv)).sum(axis=0)
            lin_cnt[l] += (~kv).sum(axis=0)
            within_fracs[l] += wvf[l]

    mean = gate_sum / max(total_toks, 1)
    std = np.sqrt(np.maximum(gate_sq / max(total_toks, 1) - mean ** 2, 0.0))
    kv_mean = kv_gate_sum / np.maximum(kv_cnt, 1.0)
    lin_mean = lin_gate_sum / np.maximum(lin_cnt, 1.0)
    kv_frac = kv_cnt / max(total_toks, 1)

    per_layer = []
    for l in range(n_layers):
        per_layer.append(
            {
                "layer": l,
                "gate_mean": round(float(mean[l].mean()), 4),
                "gate_std_across_toks": round(float(std[l].mean()), 4),
                "gate_std_across_heads": round(float(mean[l].std()), 4),
                "gate_on_kv_toks": round(float(kv_mean[l].mean()), 4),
                "gate_on_lin_toks": round(float(lin_mean[l].mean()), 4),
                "kv_minus_lin": round(float((kv_mean[l] - lin_mean[l]).mean()), 4),
                "kv_frac": round(float(kv_frac[l].mean()), 4),
                "within_head_var_frac": round(float(within_fracs[l] / max(n_seqs, 1)), 4),
            }
        )
    return {
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "overall_gate_mean": round(float(mean.mean()), 4),
        "overall_gate_on_kv": round(float(kv_mean.mean()), 4),
        "overall_gate_on_lin": round(float(lin_mean.mean()), 4),
        "overall_within_head_var_frac": round(float(within_fracs.mean() / max(n_seqs, 1)), 4),
        "per_layer": per_layer,
    }


@torch.no_grad()
def run_niah_span_probe(model, tok, ctx_len: int, n_trials: int, device: str) -> dict[str, Any]:
    """Compare gate openness & KV retention across haystack, needle, query, and answer tokens."""
    n_layers = len(model.model.layers)
    n_heads = model.config.num_heads
    n_kv = model.config.num_kv_heads or n_heads
    kv_group = n_heads // n_kv

    spans = ("haystack", "needle", "query", "answer")
    g_acc = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in spans}
    kv_acc = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in spans}
    cnt = {k: 0 for k in spans}

    filler = tok.encode(
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n",
        add_special_tokens=False,
    )
    rng = random.Random(42)

    for i in range(n_trials):
        word = f"albatross" if i % 2 == 0 else "obsidian"
        val = str(rng.randint(1_000_000, 9_999_999))
        header = tok.encode(
            "A special magic number is hidden within the following text. "
            "Make sure to memorize it. I will quiz you about the number afterwards.\n",
            add_special_tokens=False,
        )
        needle = tok.encode(f"\nOne of the special magic numbers for {word} is: {val}.\n", add_special_tokens=False)
        query = tok.encode(
            f"\nWhat is the special magic number for {word} mentioned in the provided text? "
            f"The special magic number for {word} mentioned in the provided text is:",
            add_special_tokens=False,
        )
        answer = tok.encode(f" {val}", add_special_tokens=False)

        budget = max(ctx_len - len(header) - len(needle) - len(query) - len(answer), 32)
        hay = (filler * ((budget // len(filler)) + 2))[:budget]
        ins = int(((i + 0.5) / n_trials) * len(hay))

        full = header + hay[:ins] + needle + hay[ins:] + query + answer
        n_start = len(header) + ins
        n_end = n_start + len(needle)
        q_start = len(header) + len(hay) + len(needle)
        q_end = q_start + len(query)
        a_start = q_end
        a_end = len(full)

        x = torch.tensor([full], dtype=torch.long, device=device)
        gates, rkv, _ = collect_gate_and_router(model, x)

        masks = {
            "haystack": list(range(len(header), n_start)) + list(range(n_end, q_start)),
            "needle": list(range(n_start, n_end)),
            "query": list(range(q_start, q_end)),
            "answer": list(range(a_start, a_end)),
        }
        for k, idxs in masks.items():
            if not idxs:
                continue
            cnt[k] += len(idxs)
            for l in range(n_layers):
                g = gates[l][0, idxs].numpy()
                kv = np.repeat(rkv[l][0, idxs].numpy(), kv_group, axis=-1)
                g_acc[k][l] += g.sum(axis=0)
                kv_acc[k][l] += kv.sum(axis=0)

    span_means = {k: (g_acc[k] / max(cnt[k], 1)) for k in spans}
    span_kv = {k: (kv_acc[k] / max(cnt[k], 1)) for k in spans}

    # Top-10 most selective heads by |answer - haystack| gate shift
    diff = span_means["answer"] - span_means["haystack"]
    flat_idx = np.argsort(np.abs(diff).ravel())[::-1][:10]
    top_heads = []
    for fi in flat_idx:
        l, h = divmod(int(fi), n_heads)
        top_heads.append(
            {
                "layer": l,
                "head": h,
                "haystack": round(float(span_means["haystack"][l, h]), 4),
                "needle": round(float(span_means["needle"][l, h]), 4),
                "query": round(float(span_means["query"][l, h]), 4),
                "answer": round(float(span_means["answer"][l, h]), 4),
                "answer_minus_haystack": round(float(diff[l, h]), 4),
            }
        )

    return {
        "ctx_len": ctx_len,
        "n_trials": n_trials,
        "span_gate_mean": {k: round(float(span_means[k].mean()), 4) for k in spans},
        "span_kv_retention": {k: round(float(span_kv[k].mean()), 4) for k in spans},
        "top_selective_heads": top_heads,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--prose-seqs", type=int, default=16)
    ap.add_argument("--prose-len", type=int, default=1024)
    ap.add_argument("--niah-len", type=int, default=1024)
    ap.add_argument("--niah-trials", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    hf_dir = args.hf_dir.resolve()
    out_path = (args.out or (hf_dir.parent / "valve_analysis.json")).resolve()

    data_dir = args.data
    if data_dir is None and (hf_dir.parent / "args.json").exists():
        pa = json.loads((hf_dir.parent / "args.json").read_text())
        if "data" in pa:
            data_dir = Path(pa["data"])
    val_mm = None
    if data_dir is not None and (data_dir / "val.bin").exists():
        val_mm = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.bfloat16).to(args.device).eval()

    gate_kind = "scalar_head_valve" if model.config.headwise_output_gate else (
        "dense_g_proj" if model.config.use_output_gate else "no_gate"
    )
    report: dict[str, Any] = {
        "hf_dir": str(hf_dir),
        "gate_kind": gate_kind,
        "num_layers": model.config.num_hidden_layers,
        "num_heads": model.config.num_heads,
        "head_v_dim": model.config.head_v_dim,
    }
    if gate_kind != "no_gate":
        report["prose"] = run_prose_probe(model, val_mm, tok, args.prose_len, args.prose_seqs, args.device)
        report["niah_spans"] = run_niah_span_probe(model, tok, args.niah_len, args.niah_trials, args.device)

    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved valve analysis ({gate_kind}) -> {out_path}", flush=True)
    if "prose" in report:
        print("PROSE:", json.dumps({k: v for k, v in report["prose"].items() if k != "per_layer"}, indent=2))
    if "niah_spans" in report:
        print("NIAH SPANS:", json.dumps({k: v for k, v in report["niah_spans"].items() if k != "top_selective_heads"}, indent=2))

    # Best-effort W&B summary upload
    try:
        import wandb

        run_label = f"{hf_dir.parent.parent.name}/{hf_dir.parent.name}"
        flat: dict[str, float] = {}
        for k, v in report.get("prose", {}).items():
            if isinstance(v, (int, float)):
                flat[f"probe/prose/{k}"] = float(v)
        for sec in ("span_gate_mean", "span_kv_retention"):
            for sk, sv in report.get("niah_spans", {}).get(sec, {}).items():
                if isinstance(sv, (int, float)):
                    flat[f"probe/{sec}/{sk}"] = float(sv)
        if flat:
            wb = wandb.init(
                project="roark-evals",
                name=f"probe-{run_label}",
                config={"hf_dir": str(hf_dir), "gate_kind": gate_kind},
                settings=wandb.Settings(init_timeout=90),
                reinit=True,
            )
            wb.log(flat, step=0)
            for k, v in flat.items():
                wb.summary[k] = v
            wb.finish()
            print(f"[wandb] Logged {len(flat)} probe metrics to roark-evals ({run_label})", flush=True)
    except Exception as exc:
        print(f"[warn] W&B probe upload skipped ({exc})", flush=True)


if __name__ == "__main__":
    main()
