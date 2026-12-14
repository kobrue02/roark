"""CUDA-graph long-context decode (Ark Fig. 5 protocol) + training speed benchmark.

Uses goombalab/ark's exact `benchmark_decode_throughput` (StaticArkCache / StaticForgettingCache
+ CUDA graphs) to measure Ark vs RoArk vs RoArk-Lite vs RoArk(-LoRA) vs Full Attention (FoX)
at 2B (4K-64K, batch=8, decode=256) and 400M, plus single-GPU training throughput.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

FLA_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FLA_ROOT))
sys.path.insert(0, str(FLA_ROOT / "benchmarks"))

import fla  # noqa: F401
from ark_benchmark_generation import benchmark_decode_throughput
from fla.models.ark import ArkConfig, ArkForCausalLM
from fla.models.forgetting_transformer import (
    ForgettingTransformerConfig,
    ForgettingTransformerForCausalLM,
)
from fla.models.gla import GLAForCausalLM
from train_ark_ddp import build_config


def build_roark_2b_lite(vocab_size: int = 32000) -> ArkConfig:
    """RoArk-Lite at 2B: scalar head valve, NO SwiGLU widening (-183.5M params vs Ark-2B)."""
    cfg = build_config("ark_2b", vocab_size=vocab_size, tie_word_embeddings=False)
    cfg.use_output_gate = False
    cfg.headwise_output_gate = True
    return cfg


def calibrate_ark_router_retention(model: ArkForCausalLM, target_kv: float = 0.10, device: str = "cuda") -> float:
    """Calibrate an untrained Ark/RoArk model's router bias to exact `target_kv` (e.g. 10%) retention."""
    model.eval()
    x_cal = torch.randint(0, model.config.vocab_size, (1, 2048), device=device, dtype=torch.long)

    # Collect per-layer router logits via forward hooks on input_proj, or directly from layer.attn.
    layer_logits: dict[int, list[torch.Tensor]] = {}

    hooks = []
    for idx, block in enumerate(model.model.layers):
        attn = block.attn

        def _make_hook(layer_idx: int, attn_mod):
            def _hook(_mod, args, kwargs, _out):
                h = args[0] if args else kwargs["hidden_states"]
                with torch.no_grad():
                    r_w = attn_mod.input_proj.router_proj.weight
                    r_b = attn_mod.input_proj.router_proj.bias
                    rl = torch.nn.functional.linear(h, r_w, r_b).float()
                    layer_logits.setdefault(layer_idx, []).append(rl.reshape(-1))

            return _hook

        hooks.append(attn.register_forward_hook(_make_hook(idx, attn), with_kwargs=True))

    with torch.no_grad():
        _ = model(input_ids=x_cal, use_cache=False)

    for hk in hooks:
        hk.remove()

    # Set per-layer router_threshold to the (1 - target_kv) quantile of sigmoid(router_logits)
    # so every layer retains exact `target_kv` (e.g. 10.0%) in both prefill and fused decode.
    for idx, block in enumerate(model.model.layers):
        attn = block.attn
        logits = torch.cat(layer_logits[idx])
        q = float(torch.quantile(logits, 1.0 - target_kv).item())
        attn.router_threshold = float(torch.sigmoid(torch.tensor(q)).item())

    # Quick verification via one 1024-token prefill into StaticArkCache
    from fla.models.ark.ark_cache import StaticArkCache

    cache = StaticArkCache(
        config=model.config,
        batch_size=1,
        max_cache_len=1030,
        device=torch.device(device),
        dtype=next(model.parameters()).dtype,
    )
    with torch.no_grad():
        _ = model(input_ids=x_cal[:, :1024], past_key_values=cache, use_cache=True)
    fracs = []
    for st in cache.states:
        pos = int(st._pos.reshape(-1)[0].item())
        fracs.append(float((st._n_valid.float() / max(pos, 1)).mean().item()))
    del cache
    torch.cuda.empty_cache()
    return sum(fracs) / max(len(fracs), 1)


def run_decode_suite(
    suite_name: str,
    specs: list[tuple[str, str, str | None]],
    prompt_lens: list[int],
    batch_size: int,
    max_gen_len: int,
    device: str = "cuda:0",
) -> list[dict]:
    """Run CUDA-graph decode benchmark across `specs` and `prompt_lens`."""
    print(f"\n==================== DECODE SUITE: {suite_name} (B={batch_size}, gen={max_gen_len}) ====================", flush=True)
    base_prompts = {
        pl: torch.randint(0, 2**31 - 1, (batch_size, pl), device="cpu", dtype=torch.long)
        for pl in prompt_lens
    }
    rows = []
    for label, kind, arg in specs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if kind == "hf":
            model = ArkForCausalLM.from_pretrained(arg, torch_dtype=torch.bfloat16).to(device).eval()
            cal_kv = None
        elif kind == "fox_2b":
            cfg_dict = json.loads((FLA_ROOT / "configs/forgetting_transformer_2B.json").read_text())
            cfg_dict["tie_word_embeddings"] = False
            cfg = ForgettingTransformerConfig(**cfg_dict)
            model = ForgettingTransformerForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
            cal_kv = None
        elif kind == "roark_2b_lite":
            cfg = build_roark_2b_lite(vocab_size=32000)
            model = ArkForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
            cal_kv = calibrate_ark_router_retention(model, target_kv=0.10, device=device)
        else:
            cfg = build_config(arg, vocab_size=32000, tie_word_embeddings=False)
            model = ArkForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
            cal_kv = calibrate_ark_router_retention(model, target_kv=0.10, device=device)

        nparams = sum(p.numel() for p in model.parameters())
        print(
            f"\n--- {label} ({nparams/1e6:.2f}M params"
            + (f", cal_kv={cal_kv*100:.1f}%" if cal_kv is not None else "")
            + ") ---",
            flush=True,
        )

        for pl in prompt_lens:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                m = benchmark_decode_throughput(
                    model=model,
                    batch_size=batch_size,
                    prompt_len=pl,
                    max_gen_len=max_gen_len,
                    device=device,
                    warmup_steps=4,
                    use_cuda_graph=True,
                    prefill_input_ids_base=base_prompts[pl],
                )
                kv_frac = (1.0 - m["compression_ratio"]) if m["compression_ratio"] is not None else 1.0
                ms_per_tok = (m["elapsed_s"] / max_gen_len) * 1000.0
                rec = {
                    "suite": suite_name,
                    "label": label,
                    "params_M": round(nparams / 1e6, 2),
                    "batch_size": batch_size,
                    "prompt_len": pl,
                    "max_gen_len": max_gen_len,
                    "tok_per_s": round(m["throughput_toks_per_s"], 1),
                    "ms_per_step": round(ms_per_tok, 3),
                    "kv_frac": round(kv_frac, 4),
                    "state_numel_1seq": int(m["state_numel_single_seq"]),
                    "kv_numel_1seq": int(m["kv_cache_numel_single_seq"]),
                    "peak_gb": round(m["peak_gb"], 2),
                    "cuda_graph": bool(m["graph_enabled"] > 0),
                }
                rows.append(rec)
                print(
                    f"  L={pl:5d} | {rec['tok_per_s']:7.1f} tok/s ({rec['ms_per_step']:6.2f} ms/step) | "
                    f"kv={rec['kv_frac']*100:4.1f}% | mem_elems={(rec['state_numel_1seq']+rec['kv_numel_1seq'])/1e6:6.2f}M | "
                    f"peak={rec['peak_gb']:5.2f} GB | cg={rec['cuda_graph']}",
                    flush=True,
                )
            except Exception as exc:
                print(f"  L={pl:5d} | ERROR: {type(exc).__name__}: {exc}", flush=True)
                rows.append({"suite": suite_name, "label": label, "prompt_len": pl, "error": str(exc)})

        del model
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def bench_train_step(variant: str, seq_len: int, batch_size: int, grad_ckpt: bool) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = build_config(variant, vocab_size=32000, tie_word_embeddings=False)
    is_ark = isinstance(cfg, ArkConfig)
    model = (ArkForCausalLM(cfg) if is_ark else GLAForCausalLM(cfg)).cuda().train()
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, fused=True)
    x = torch.randint(0, 32000, (batch_size, seq_len), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, labels=x, use_cache=False, **({"flush_and_update_lambda": True} if is_ark else {}))
            loss = out.loss + (out.aux_loss if (is_ark and out.aux_loss is not None) else 0.0)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 8
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tok_s = (batch_size * seq_len) / dt
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    nparams = sum(p.numel() for p in model.parameters())
    del model, opt
    torch.cuda.empty_cache()
    return {
        "variant": variant,
        "params_M": round(nparams / 1e6, 2),
        "seq_len": seq_len,
        "batch_size": batch_size,
        "grad_ckpt": grad_ckpt,
        "tok_per_s_1gpu": round(tok_s, 0),
        "step_ms": round(dt * 1000, 1),
        "peak_gb": round(peak_gb, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("decode_and_speed_bench.json"))
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    out = {"gpu": torch.cuda.get_device_name(0), "decode_2b": [], "decode_400m": [], "train_1gpu": []}

    # 1. Exact Ark Fig. 5 protocol: 2B models, batch=8, decode=256, prompt=4K..64K
    out["decode_2b"] = run_decode_suite(
        suite_name="2B_Fig5_B8",
        specs=[
            ("Ark-2B", "variant", "ark_2b"),
            ("RoArk-2B", "variant", "roark_2b"),
            ("RoArk-Lite-2B", "roark_2b_lite", None),
            ("RoArk(-LoRA)-2B", "variant", "roark_2b_pure"),
            ("FoX-2B (Full Attn)", "fox_2b", None),
        ],
        prompt_lens=[4096, 16384, 32768, 65536],
        batch_size=8,
        max_gen_len=256,
    )

    # 2. 400M SlimPajama-config models calibrated identically to 10.0% KV
    specs_400m: list[tuple[str, str, str | None]] = [
        ("Ark-400M", "variant", "ark_400m"),
        ("RoArk-400M", "variant", "roark_400m"),
        ("RoArk-Lite-400M", "variant", "roark_400m_noreinvest"),
        ("RoArk(-LoRA)-400M", "variant", "roark_400m_pure"),
    ]

    out["decode_400m"] = run_decode_suite(
        suite_name="400M_B8",
        specs=specs_400m,
        prompt_lens=[4096, 16384, 32768, 65536],
        batch_size=8,
        max_gen_len=256,
    )

    # 3. Single-H100 training throughput across all variants
    if not args.skip_train:
        print("\n==================== 1x H100 TRAINING THROUGHPUT ====================", flush=True)
        train_cases = [
            ("ark_400m", 2048, 8, False),
            ("roark_400m", 2048, 8, False),
            ("roark_400m_noreinvest", 2048, 8, False),
            ("roark_400m_pure", 2048, 8, False),
            ("roark_400m_nogate_mlp", 2048, 8, False),
            ("gla_400m", 2048, 8, False),
            ("rogla_400m", 2048, 8, False),
            ("ark_800m", 4096, 4, True),
            ("roark_800m", 4096, 4, True),
            ("roark_800m_pure", 4096, 4, True),
        ]
        for v, T, B, gc_flag in train_cases:
            r = bench_train_step(v, T, B, gc_flag)
            out["train_1gpu"].append(r)
            print(
                f"  {v:22s} T={T:4d} B={B} gc={str(gc_flag):5s} | {r['params_M']:6.2f}M | "
                f"{r['tok_per_s_1gpu']/1e3:5.1f}k tok/s | {r['peak_gb']:5.2f} GB",
                flush=True,
            )

    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
