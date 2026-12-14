"""Export a train_ark_ddp.py checkpoint (ckpt.pt + args.json) to a HuggingFace directory.

The exported directory contains:
  - config.json (with RoArk flags: headwise_output_gate, lin_qk_bias, batch_pooled_budget)
  - model.safetensors (BF16 by default)
  - tokenizer files (from meta.json, e.g. gpt2)
  - export_meta.json (provenance: step, variant, nparams, source_ckpt)

Usage:
    .venv/bin/python export_ckpt_to_hf.py --run-dir runs_400m/ark400m_vanilla/seed0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import fla.models.ark  # noqa: F401
import fla.models.gla  # noqa: F401
from train_ark_ddp import build_config


def strip_state_dict_prefixes(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v
    return cleaned


def export_run(
    run_dir: Path,
    out_dir: Path | None = None,
    ckpt_path: Path | None = None,
    dtype_str: str = "bfloat16",
) -> Path:
    run_dir = run_dir.resolve()
    out_dir = (out_dir or (run_dir / "hf")).resolve()
    ckpt_path = (ckpt_path or (run_dir / "ckpt.pt")).resolve()

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    args_path = run_dir / "args.json"
    if not args_path.exists():
        raise FileNotFoundError(f"args.json not found: {args_path}")
    run_args = json.loads(args_path.read_text())

    data_dir = Path(run_args["data"])
    meta_path = data_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        vocab_size = int(meta["vocab_size"])
        tok_name = meta.get("tokenizer", "gpt2")
    else:
        vocab_size = int(run_args.get("vocab_size", 50257))
        tok_name = run_args.get("tokenizer", "gpt2")

    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        cfg = AutoConfig.from_pretrained(run_dir)
    else:
        cfg = build_config(
            run_args["variant"],
            vocab_size,
            target_budget=run_args.get("target_budget"),
            tie_word_embeddings=not bool(run_args.get("untied_embeddings", False)),
        )

    tok = AutoTokenizer.from_pretrained(tok_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.bos_token_id is not None:
        cfg.bos_token_id = int(tok.bos_token_id)
    if tok.eos_token_id is not None:
        cfg.eos_token_id = int(tok.eos_token_id)
    if tok.pad_token_id is not None:
        cfg.pad_token_id = int(tok.pad_token_id)

    torch_dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}[dtype_str]
    cfg.torch_dtype = dtype_str

    print(f"Loading checkpoint {ckpt_path} ...", flush=True)
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = strip_state_dict_prefixes(st["model"] if isinstance(st, dict) and "model" in st else st)
    step = int(st.get("step", -1)) if isinstance(st, dict) else -1

    model = AutoModelForCausalLM.from_config(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Allow tied lm_head.weight to be missing if only embeddings.weight was stored
    non_tied_missing = [k for k in missing if not (cfg.tie_word_embeddings and k == "lm_head.weight")]
    if non_tied_missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={non_tied_missing}, unexpected={unexpected}")
    if cfg.tie_word_embeddings:
        model.tie_weights()

    nparams = sum(p.numel() for p in model.parameters())
    model = model.to(dtype=torch_dtype).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)

    export_meta = {
        "variant": run_args.get("variant"),
        "run_name": run_args.get("run_name"),
        "step": step,
        "nparams": nparams,
        "dtype": dtype_str,
        "tokenizer": tok_name,
        "source_ckpt": str(ckpt_path),
    }
    (out_dir / "export_meta.json").write_text(json.dumps(export_meta, indent=2))
    print(f"Exported HF model ({nparams/1e6:.2f}M, {dtype_str}, step={step}) -> {out_dir}", flush=True)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32", "float16"])
    args = ap.parse_args()
    export_run(args.run_dir, args.out_dir, args.ckpt, args.dtype)


if __name__ == "__main__":
    main()
