"""Single-H100 training & prefill/decode latency benchmark for Ark / RoArk / GLA paper table.

Usage:
    .venv/bin/python bench_speed.py --out speed_bench.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from fla.models.ark import ArkConfig, ArkForCausalLM
from fla.models.ark.ark_cache import StaticArkCache
from fla.models.gla import GLAForCausalLM
from train_ark_ddp import build_config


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

    # Warmup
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
    ap.add_argument("--out", type=Path, default=Path("speed_bench.json"))
    args = ap.parse_args()

    cases = [
        ("ark_400m", 2048, 8, False),
        ("roark_400m", 2048, 8, False),
        ("roark_400m_pure", 2048, 8, False),
        ("gla_400m", 2048, 8, False),
        ("rogla_400m", 2048, 8, False),
        ("ark_800m", 4096, 4, True),
        ("roark_800m", 4096, 4, True),
    ]
    rows = []
    for v, T, B, gc in cases:
        r = bench_train_step(v, T, B, gc)
        rows.append(r)
        print(f"{v:18s} T={T:4d} B={B} gc={str(gc):5s} | {r['params_M']:6.2f}M | {r['tok_per_s_1gpu']/1e3:5.1f}k tok/s | {r['peak_gb']:5.2f} GB", flush=True)

    args.out.write_text(json.dumps(rows, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
