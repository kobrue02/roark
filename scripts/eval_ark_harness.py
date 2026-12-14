"""Paper-grade evaluation harness for Ark / RoArk HF checkpoints on Hopper H100.

Runs two complementary benchmark suites matching the Ark paper (Tables 5, 6, 17, 18):
  1. Zero-shot LM & commonsense benchmarks via lm-evaluation-harness:
       lambada_openai, piqa, hellaswag, winogrande, arc_easy, arc_challenge, boolq
     (+ optional QA/retrieval tasks via --include-qa: squad_completion, triviaqa, drop)
  2. Multi-length RULER-style NIAH-1 / NIAH-2 / NIAH-3 at 1024 / 2048 / 4096 / 8192
     using ArkForCausalLM.generate() with StaticArkCache (tests the true 10%-KV
     recurrent+sparse decode path AND logs actual empirical KV retention rate).

Uses a thin ArkHFLM(HFLM) subclass to handle Ark's no-padding prefill contract cleanly:
  - Batched loglikelihood strips attention_mask (causal right-padding is invisible)
  - Generative tasks strip left-padding per example and decode with StaticArkCache

Usage:
    .venv/bin/python eval_ark_harness.py --hf-dir runs_400m/ark400m_vanilla/seed0/hf
"""

from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla.models.ark  # noqa: F401
import fla.models.gla  # noqa: F401
from fla.models.ark.ark_cache import StaticArkCache


CORE_LM_TASKS = [
    "lambada_openai",
    "piqa",
    "hellaswag",
    "winogrande",
    "arc_easy",
    "arc_challenge",
    "boolq",
]

RECALL_TASKS = [
    "squad_completion",
    "swde",
    "fda",
]

QA_TASKS = [
    "triviaqa",
    "drop",
]

NIAH_WORDS = [
    "albatross", "beryllium", "cinnabar", "delphinium", "edelweiss",
    "florentine", "galvanize", "heliotrope", "incandescent", "juniper",
    "kaleidoscope", "labyrinth", "malachite", "nautilus", "obsidian",
    "peregrine", "quicksilver", "rhododendron", "salamander", "tourmaline",
    "ultraviolet", "vermilion", "wisteria", "xenolith", "yarrow", "zirconium",
]

FALLBACK_ESSAY = (
    "In the study of complex systems, engineers often examine how local decisions accumulate into global structure. "
    "When designing high-throughput instruments, careful attention to memory hierarchy, numerical stability, and "
    "deterministic scheduling can reduce energy consumption without sacrificing precision. Historical archives of "
    "scientific computing show that seemingly modest simplifications frequently unlock entirely new regimes of scale. "
    "Observers across disciplines—from fluid dynamics and astronomy to compilers and telecommunications—repeatedly "
    "rediscover that removing redundant projections makes interfaces easier to verify and faster to optimize. "
    "During field expeditions in alpine valleys, researchers cataloged mineral strata, seasonal meltwater flow, and "
    "long-term atmospheric trends using portable loggers that operated reliably for months on modest batteries. "
    "Meanwhile, librarians and archivists developed indexing conventions that balance compact summaries against "
    "exact citations, enabling scholars to locate rare manuscripts within minutes rather than weeks. "
)


def build_ark_hflm(hf_dir: Path, batch_size: int, device: str):
    """Wrap lm-eval's HFLM to respect Ark's unpadded prefill / StaticArkCache contract."""
    from lm_eval.models.huggingface import HFLM

    class ArkHFLM(HFLM):
        def _model_call(self, inps, attn_mask=None, labels=None):
            # Ark's causal kernels disallow padded attention_mask; right-padding after
            # sequence end cannot influence earlier causal logits, so omit attn_mask.
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model(input_ids=inps, use_cache=False).logits

        def _model_generate(self, context, max_length, stop, **generation_kwargs):
            # Cap at 48 tokens (Ark Appendix A.2 for SWDE/FDA/SQuAD).
            # Non-Ark models (e.g. GLA) use fast batched HFLM generation directly.
            generation_kwargs.pop("past_key_values", None)
            generation_kwargs.pop("use_cache", None)
            capped_max_len = min(int(max_length), int(context.shape[1]) + 48)

            if getattr(self.model.config, "model_type", None) != "ark":
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return super()._model_generate(context, capped_max_len, stop, **generation_kwargs)

            # Ark prefill disallows padded inputs; decode each unpadded prompt directly
            # with a single reusable StaticArkCache + verified CUDA-graph decode step
            # (~10x faster than reallocating cache + eager decode per prompt).
            pad_id = self.tokenizer.pad_token_id
            if pad_id is None:
                pad_id = self.tokenizer.eos_token_id
            eos_id = self.tokenizer.eos_token_id
            stop_strs = [s for s in (stop or []) if isinstance(s, str) and s]

            outputs = []
            max_out_len = 0
            model_dtype = next(self.model.parameters()).dtype
            max_ctx = max(4096, int(getattr(self.model.config, "max_position_embeddings", 4096))) + 128

            def _ensure_reusable_cache(device):
                if getattr(self, "_ark_reuse_cache", None) is None:
                    self._ark_reuse_cache = StaticArkCache(
                        config=self.model.config,
                        batch_size=1,
                        max_cache_len=max_ctx,
                        device=device,
                        dtype=model_dtype,
                    )
                    self._ark_cg_state = None  # None=uninitialized, False=disabled, dict=active

            def _rebind_static_buffers(cache, saved_layers):
                for st, saved in zip(cache.states, saved_layers):
                    for attr in ("_h_mean", "_h_log_mass", "_h_log_mass_next", "_retained_decode_bound"):
                        dst = saved[attr]
                        src = getattr(st, attr, None)
                        if dst is not None and src is not None:
                            dst.copy_(src)
                            setattr(st, attr, dst)
                        elif dst is not None or src is not None:
                            return False
                return True

            def _init_cuda_graph(cache, inp):
                # Run eager reference for 4 tokens, then capture CUDA graph on same prompt and verify exact match
                try:
                    cache.reset()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        out0 = self.model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
                        nxt0 = out0.logits[:, -1].argmax(dim=-1, keepdim=True)
                        eager_ref = [int(nxt0.item())]
                        cur = nxt0
                        for _ in range(3):
                            o = self.model(input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
                            cur = o.logits[:, -1].argmax(dim=-1, keepdim=True)
                            eager_ref.append(int(cur.item()))

                    # Re-prefill cleanly, snapshot static tensor handles, warmup + capture graph on side stream
                    cache.reset()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        out1 = self.model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
                        nxt1 = out1.logits[:, -1].argmax(dim=-1, keepdim=True)
                        saved_layers = []
                        for st in cache.states:
                            saved_layers.append({
                                "_h_mean": st._h_mean,
                                "_h_log_mass": st._h_log_mass,
                                "_h_log_mass_next": st._h_log_mass_next,
                                "_retained_decode_bound": st._retained_decode_bound,
                            })
                        static_in = torch.empty((1, 1), dtype=torch.long, device=inp.device)
                        static_out = torch.empty((1, 1), dtype=torch.long, device=inp.device)
                        static_in.copy_(nxt1)
                        stream = torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            for _ in range(2):
                                o = self.model(input_ids=static_in, past_key_values=cache, use_cache=True, logits_to_keep=1)
                                static_out.copy_(o.logits[:, -1].argmax(dim=-1, keepdim=True))
                                static_in.copy_(static_out)
                        torch.cuda.current_stream().wait_stream(stream)

                        # Capture graph (keep cache state valid by resetting + re-prefilling after capture)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.stream(stream):
                            with torch.cuda.graph(graph, stream=stream):
                                o = self.model(input_ids=static_in, past_key_values=cache, use_cache=True, logits_to_keep=1)
                                static_out.copy_(o.logits[:, -1].argmax(dim=-1, keepdim=True))
                        torch.cuda.current_stream().wait_stream(stream)

                    # Verify exact parity against eager_ref on the exact same prompt
                    cache.reset()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        outv = self.model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
                        nxtv = outv.logits[:, -1].argmax(dim=-1, keepdim=True)
                    if not _rebind_static_buffers(cache, saved_layers):
                        raise RuntimeError("Static buffer mismatch during rebind")
                    cg_toks = [int(nxtv.item())]
                    static_in.copy_(nxtv)
                    for _ in range(3):
                        graph.replay()
                        cg_toks.append(int(static_out.item()))
                        static_in.copy_(static_out)

                    if cg_toks != eager_ref:
                        print(f"[ArkHFLM] CUDA-graph decode parity mismatch ({cg_toks} != {eager_ref}); falling back to eager.", flush=True)
                        return False
                    print(f"[ArkHFLM] Verified bit-exact CUDA-graph decode (4-tok parity OK: {cg_toks})", flush=True)
                    return {
                        "graph": graph,
                        "static_in": static_in,
                        "static_out": static_out,
                        "saved_layers": saved_layers,
                    }
                except Exception as exc:
                    print(f"[ArkHFLM] CUDA-graph decode capture unavailable ({exc}); using reusable-cache eager decode.", flush=True)
                    return False

            for i in range(context.shape[0]):
                seq = context[i]
                if pad_id is not None and seq.numel() > 1:
                    non_pad = (seq != pad_id).nonzero(as_tuple=False)
                    if non_pad.numel() > 0:
                        seq = seq[non_pad[0].item():]
                inp = seq.unsqueeze(0).contiguous()
                prompt_len = int(inp.shape[1])
                max_new = min(max(1, int(max_length) - prompt_len), 48)

                _ensure_reusable_cache(inp.device)
                use_reuse = (prompt_len + max_new + 8) <= max_ctx
                if use_reuse:
                    cache = self._ark_reuse_cache
                    if self._ark_cg_state is None and inp.is_cuda:
                        self._ark_cg_state = _init_cuda_graph(cache, inp)
                    cache.reset()
                else:
                    cache = StaticArkCache(
                        config=self.model.config,
                        batch_size=1,
                        max_cache_len=prompt_len + max_new + 4,
                        device=inp.device,
                        dtype=model_dtype,
                    )

                gen_ids: list[int] = []
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    out = self.model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    cg = self._ark_cg_state if use_reuse else False
                    can_cg = bool(cg) and _rebind_static_buffers(cache, cg["saved_layers"])
                    for step_idx in range(max_new):
                        tid = int(nxt.item())
                        gen_ids.append(tid)
                        if eos_id is not None and tid == eos_id:
                            break
                        if stop_strs and (step_idx % 4 == 3 or "\n" in self.tokenizer.decode([tid])):
                            txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                            if any(s in txt for s in stop_strs):
                                break
                        if step_idx + 1 < max_new:
                            if can_cg:
                                cg["static_in"].copy_(nxt)
                                cg["graph"].replay()
                                nxt = cg["static_out"]
                            else:
                                out = self.model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                                nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)

                gen_t = torch.tensor(gen_ids, dtype=context.dtype, device=context.device)
                pad_prefix = context.shape[1] - prompt_len
                parts = []
                if pad_prefix > 0:
                    parts.append(torch.full((pad_prefix,), pad_id if pad_id is not None else 0, dtype=context.dtype, device=context.device))
                parts.append(seq)
                parts.append(gen_t)
                full_row = torch.cat(parts, dim=0)
                outputs.append(full_row)
                max_out_len = max(max_out_len, int(full_row.shape[0]))

            batched = torch.full(
                (len(outputs), max_out_len),
                pad_id if pad_id is not None else 0,
                dtype=context.dtype,
                device=context.device,
            )
            for i, o in enumerate(outputs):
                batched[i, : o.shape[0]] = o
            return batched

    return ArkHFLM(
        pretrained=str(hf_dir),
        dtype="bfloat16",
        device=device,
        batch_size=batch_size,
        trust_remote_code=False,
    )


def run_lm_eval(
    hf_dir: Path,
    tasks: list[str],
    batch_size: int,
    limit: int | None,
    device: str,
) -> dict[str, Any]:
    import lm_eval

    lm = build_ark_hflm(hf_dir, batch_size=batch_size, device=device)
    t0 = time.time()
    raw = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        batch_size=batch_size,
        limit=limit,
        log_samples=False,
    )
    elapsed = time.time() - t0

    summary: dict[str, Any] = {"elapsed_s": round(elapsed, 1), "tasks": {}}
    results = raw.get("results", {})
    for task_name, metrics in results.items():
        clean = {}
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                clean[k] = round(float(v), 5)
        summary["tasks"][task_name] = clean

    # Compute Ark Table 5 core average (prefer acc_norm if present, else acc)
    core_scores = []
    for t in CORE_LM_TASKS:
        if t in summary["tasks"]:
            m = summary["tasks"][t]
            val = m.get("acc_norm,none", m.get("acc,none"))
            if val is not None:
                core_scores.append(val)
    if core_scores:
        summary["core_avg_acc"] = round(sum(core_scores) / len(core_scores), 5)

    # Free GPU memory before NIAH
    del lm
    torch.cuda.empty_cache()
    return summary


def load_essay_tokens(tok, data_dir: Path | None, min_tokens: int = 32768) -> list[int]:
    """Build deterministic prose haystack tokens from val.bin (if available) or fallback essay."""
    if data_dir is not None and (data_dir / "val.bin").exists():
        mm = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
        if len(mm) >= min_tokens:
            # Skip first 4096 tokens to stay disjoint from val_loss slice 0 if desired
            start = min(8192, max(0, len(mm) - min_tokens - 1))
            return [int(x) for x in mm[start : start + min_tokens]]
    base = tok.encode(FALLBACK_ESSAY, add_special_tokens=False)
    reps = (min_tokens // len(base)) + 2
    return (base * reps)[:min_tokens]


@torch.no_grad()
def measure_kv_frac_from_cache(cache: StaticArkCache, seq_len: int) -> float:
    fracs = []
    for layer_state in cache.states:
        if hasattr(layer_state, "_n_valid") and layer_state._n_valid is not None:
            fracs.append(float(layer_state._n_valid.float().mean().item()) / max(seq_len, 1))
    return float(sum(fracs) / len(fracs)) if fracs else float("nan")


@torch.no_grad()
def run_niah_suite(
    hf_dir: Path,
    lengths: list[int],
    n_trials: int,
    data_dir: Path | None,
    device: str,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.bfloat16).to(device).eval()

    repeat_filler = tok.encode(
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n",
        add_special_tokens=False,
    )
    essay_pool = load_essay_tokens(tok, data_dir, min_tokens=max(lengths) + 8192)

    py_rng = random.Random(42)
    depths = np.linspace(0.05, 0.95, n_trials).tolist()

    tasks_spec = [
        ("niah_1_repeat_num", "repeat", "number"),
        ("niah_2_essay_num", "essay", "number"),
        ("niah_3_essay_uuid", "essay", "uuid"),
    ]

    report: dict[str, Any] = {
        "lengths": lengths,
        "n_trials": n_trials,
        "max_new_tokens": max_new_tokens,
        "results": {},
    }
    t0 = time.time()

    for task_name, haystack_kind, needle_kind in tasks_spec:
        report["results"][task_name] = {}
        for ctx_len in lengths:
            em_hits = 0
            prefix_hits = 0
            kv_fracs = []

            for trial_idx, depth in enumerate(depths):
                word = NIAH_WORDS[(trial_idx * 7 + ctx_len) % len(NIAH_WORDS)]
                if needle_kind == "number":
                    value = str(py_rng.randint(1_000_000, 9_999_999))
                    header_text = (
                        "A special magic number is hidden within the following text. "
                        "Make sure to memorize it. I will quiz you about the number afterwards.\n"
                    )
                    needle_text = f"\nOne of the special magic numbers for {word} is: {value}.\n"
                    query_text = (
                        f"\nWhat is the special magic number for {word} mentioned in the provided text? "
                        f"The special magic number for {word} mentioned in the provided text is:"
                    )
                else:
                    u_bytes = bytes(py_rng.getrandbits(8) for _ in range(16))
                    value = str(uuid.UUID(bytes=u_bytes, version=4))
                    header_text = (
                        "A special magic uuid is hidden within the following text. "
                        "Make sure to memorize it. I will quiz you about the uuid afterwards.\n"
                    )
                    needle_text = f"\nOne of the special magic uuids for {word} is: {value}.\n"
                    query_text = (
                        f"\nWhat is the special magic uuid for {word} mentioned in the provided text? "
                        f"The special magic uuid for {word} mentioned in the provided text is:"
                    )

                header_toks = tok.encode(header_text, add_special_tokens=False)
                needle_toks = tok.encode(needle_text, add_special_tokens=False)
                query_toks = tok.encode(query_text, add_special_tokens=False)
                budget = max(ctx_len - len(header_toks) - len(needle_toks) - len(query_toks), 32)

                if haystack_kind == "repeat":
                    hay = (repeat_filler * ((budget // len(repeat_filler)) + 2))[:budget]
                else:
                    off = (trial_idx * 997) % max(len(essay_pool) - budget, 1)
                    hay = essay_pool[off : off + budget]

                ins = int(depth * len(hay))
                prompt_ids = header_toks + hay[:ins] + needle_toks + hay[ins:] + query_toks
                inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

                is_ark = getattr(model.config, "model_type", "") == "ark"
                gen_extra = {}
                cache = None
                if is_ark:
                    cache = StaticArkCache(
                        config=model.config,
                        batch_size=1,
                        max_cache_len=inp.shape[1] + max_new_tokens + 4,
                        device=torch.device(device),
                        dtype=torch.bfloat16,
                    )
                    gen_extra["past_key_values"] = cache
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    gen = model.generate(
                        input_ids=inp,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        num_beams=1,
                        use_cache=True,
                        pad_token_id=tok.pad_token_id,
                        **gen_extra,
                    )
                gen_text = tok.decode(gen[0, inp.shape[1]:], skip_special_tokens=True).strip().lower()
                if value.lower() in gen_text:
                    em_hits += 1
                if value[:4].lower() in gen_text:
                    prefix_hits += 1
                kv_fracs.append(measure_kv_frac_from_cache(cache, int(gen.shape[1])) if cache is not None else 0.0)

            em = em_hits / max(n_trials, 1)
            pref = prefix_hits / max(n_trials, 1)
            avg_kv = float(np.nanmean(kv_fracs)) if kv_fracs else float("nan")
            report["results"][task_name][str(ctx_len)] = {
                "em": round(em, 4),
                "prefix4_hit": round(pref, 4),
                "kv_frac": round(avg_kv, 4),
            }
            print(
                f"  NIAH {task_name:18s} @ {ctx_len:5d}: EM={em*100:5.1f}%  prefix4={pref*100:5.1f}%  kv_frac={avg_kv:.3f}",
                flush=True,
            )

    report["elapsed_s"] = round(time.time() - t0, 1)
    del model
    torch.cuda.empty_cache()
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (default: <hf-dir>/../eval_report.json)")
    ap.add_argument("--data", type=Path, default=None, help="Optional data dir containing val.bin for NIAH-2/3 essay haystack")
    ap.add_argument("--tasks", nargs="+", default=None, help="Explicit lm-eval task list (overrides default core suite)")
    ap.add_argument("--include-recall", action="store_true", help="Also run Ark Table 6 recall tasks (squad_completion, swde, fda)")
    ap.add_argument("--include-qa", action="store_true", help="Also run QA tasks (triviaqa, drop)")
    ap.add_argument("--batch-size", type=int, default=16, help="Batch size for lm-eval loglikelihood")
    ap.add_argument("--limit", type=int, default=None, help="Optional per-task example cap (for smoke tests)")
    ap.add_argument("--skip-lm-eval", action="store_true")
    ap.add_argument("--skip-niah", action="store_true")
    ap.add_argument("--niah-lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    ap.add_argument("--niah-trials", type=int, default=20)
    ap.add_argument("--niah-max-new-tokens", type=int, default=48)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    hf_dir = args.hf_dir.resolve()
    out_path = (args.out or (hf_dir.parent / "eval_report.json")).resolve()

    export_meta = {}
    meta_file = hf_dir / "export_meta.json"
    if meta_file.exists():
        export_meta = json.loads(meta_file.read_text())

    # Auto-detect data dir from parent args.json if not explicitly supplied
    data_dir = args.data
    if data_dir is None and (hf_dir.parent / "args.json").exists():
        parent_args = json.loads((hf_dir.parent / "args.json").read_text())
        if "data" in parent_args:
            data_dir = Path(parent_args["data"])

    report: dict[str, Any] = {}
    if out_path.exists():
        try:
            report = json.loads(out_path.read_text())
        except Exception:
            report = {}
    report["hf_dir"] = str(hf_dir)
    if export_meta:
        report["meta"] = export_meta

    if not args.skip_lm_eval:
        tasks = list(args.tasks) if args.tasks else list(CORE_LM_TASKS)
        if args.tasks is None:
            if args.include_recall:
                tasks.extend(RECALL_TASKS)
            if args.include_qa:
                tasks.extend(QA_TASKS)
        print(f"=== Running lm-eval ({len(tasks)} tasks, bs={args.batch_size}, limit={args.limit}): {tasks} ===", flush=True)
        new_lm = run_lm_eval(
            hf_dir=hf_dir,
            tasks=tasks,
            batch_size=args.batch_size,
            limit=args.limit,
            device=args.device,
        )
        if "lm_eval" in report and isinstance(report["lm_eval"], dict):
            merged_tasks = dict(report["lm_eval"].get("tasks", {}))
            merged_tasks.update(new_lm.get("tasks", {}))
            report["lm_eval"].update(new_lm)
            report["lm_eval"]["tasks"] = merged_tasks
        else:
            report["lm_eval"] = new_lm

    if not args.skip_niah:
        print(f"=== Running RULER NIAH-1/2/3 (lengths={args.niah_lengths}, trials={args.niah_trials}) ===", flush=True)
        report["niah"] = run_niah_suite(
            hf_dir=hf_dir,
            lengths=args.niah_lengths,
            n_trials=args.niah_trials,
            data_dir=data_dir,
            device=args.device,
            max_new_tokens=args.niah_max_new_tokens,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== Saved eval report -> {out_path} ===", flush=True)
    if "lm_eval" in report:
        print("LM-EVAL SUMMARY:", json.dumps(report["lm_eval"], indent=2), flush=True)

    # Best-effort W&B summary upload so all eval numbers are viewable even if cluster SSH is offline
    try:
        import wandb

        run_label = f"{hf_dir.parent.parent.name}/{hf_dir.parent.name}"
        flat: dict[str, float] = {}
        tasks_map = report.get("lm_eval", {}).get("tasks", {})
        for tname, tdict in tasks_map.items():
            for mk, mv in tdict.items():
                if isinstance(mv, (int, float)) and not mk.endswith("_stderr,none"):
                    clean_k = mk.replace(",none", "")
                    flat[f"lm/{tname}/{clean_k}"] = float(mv)
        # Compute paper 5-Avg (PIQA, HellaSwag norm, WinoGrande, ARC-e, ARC-c norm) if present
        req5 = [
            ("piqa", "acc,none"),
            ("hellaswag", "acc_norm,none"),
            ("winogrande", "acc,none"),
            ("arc_easy", "acc,none"),
            ("arc_challenge", "acc_norm,none"),
        ]
        if all(t in tasks_map and m in tasks_map[t] for t, m in req5):
            flat["lm/5_avg"] = sum(float(tasks_map[t][m]) for t, m in req5) / 5.0
        for ntask, ndict in report.get("niah", {}).get("results", {}).items():
            for ctx_s, cdict in ndict.items():
                if isinstance(cdict, dict):
                    for mk in ("em", "prefix4", "kv_frac"):
                        if mk in cdict and isinstance(cdict[mk], (int, float)):
                            flat[f"niah/{ntask}/{ctx_s}/{mk}"] = float(cdict[mk])
        if flat:
            wb = wandb.init(
                project="roark-evals",
                name=f"eval-{run_label}",
                config={"hf_dir": str(hf_dir), "meta": export_meta},
                settings=wandb.Settings(init_timeout=90),
                reinit=True,
            )
            wb.log(flat, step=0)
            for k, v in flat.items():
                wb.summary[k] = v
            wb.finish()
            print(f"[wandb] Logged {len(flat)} eval metrics to roark-evals ({run_label})", flush=True)
    except Exception as exc:
        print(f"[warn] W&B eval upload skipped ({exc})", flush=True)


if __name__ == "__main__":
    main()
