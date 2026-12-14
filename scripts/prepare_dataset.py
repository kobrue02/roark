"""Stream and pre-tokenize HuggingFaceFW/fineweb-edu (sample-10BT) into flat uint16 memmaps.

Usage:
    python scripts/prepare_fineweb.py --out data/fineweb_2p5b --train-tokens 2500000000 --val-tokens 10000000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/fineweb_2p5b"))
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--subset", default="sample-10BT")
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--train-tokens", type=int, default=2_500_000_000)
    ap.add_argument("--val-tokens", type=int, default=10_000_000)
    ap.add_argument("--batch-docs", type=int, default=1024)
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("train_tokens") == args.train_tokens and meta.get("val_tokens") == args.val_tokens:
            print(f"Already prepared at {args.out}: {meta}", flush=True)
            return

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    tok.model_max_length = 10_000_000
    assert tok.vocab_size <= 65535, f"vocab_size {tok.vocab_size} does not fit in uint16"
    eos = int(tok.eos_token_id)

    val_path = args.out / "val.bin"
    train_path = args.out / "train.bin"
    val_mm = np.memmap(val_path, dtype=np.uint16, mode="w+", shape=(args.val_tokens,))
    train_mm = np.memmap(train_path, dtype=np.uint16, mode="w+", shape=(args.train_tokens,))

    ds_kwargs = {"split": "train", "streaming": True}
    if args.subset and args.subset != "default":
        ds_kwargs["name"] = args.subset
    ds = load_dataset(args.dataset, **ds_kwargs)
    t0 = time.time()
    val_pos = 0
    train_pos = 0
    docs = 0
    buf: list[str] = []

    def flush_batch(texts: list[str]) -> None:
        nonlocal val_pos, train_pos
        enc = tok(texts, add_special_tokens=False)["input_ids"]
        pieces = []
        for ids in enc:
            if ids:
                pieces.append(np.asarray(ids, dtype=np.uint16))
                pieces.append(np.asarray([eos], dtype=np.uint16))
        if not pieces:
            return
        flat = np.concatenate(pieces)
        idx = 0
        n = flat.size
        if val_pos < args.val_tokens:
            take = min(n, args.val_tokens - val_pos)
            val_mm[val_pos : val_pos + take] = flat[:take]
            val_pos += take
            idx += take
        if idx < n and train_pos < args.train_tokens:
            take = min(n - idx, args.train_tokens - train_pos)
            train_mm[train_pos : train_pos + take] = flat[idx : idx + take]
            train_pos += take

    next_report = 100_000_000
    for row in ds:
        txt = row.get("text", "")
        if not txt:
            continue
        buf.append(txt)
        docs += 1
        if len(buf) >= args.batch_docs:
            flush_batch(buf)
            buf.clear()
            if train_pos >= next_report or train_pos >= args.train_tokens:
                dt = time.time() - t0
                rate = (val_pos + train_pos) / max(dt, 1e-6) / 1e6
                print(
                    f"docs={docs:,} val={val_pos/1e6:.1f}M/{args.val_tokens/1e6:.1f}M "
                    f"train={train_pos/1e6:.1f}M/{args.train_tokens/1e6:.1f}M "
                    f"({rate:.2f}M tok/s, {dt:.0f}s)",
                    flush=True,
                )
                next_report += 100_000_000
            if train_pos >= args.train_tokens:
                break

    if buf and train_pos < args.train_tokens:
        flush_batch(buf)

    val_mm.flush()
    train_mm.flush()
    assert val_pos == args.val_tokens and train_pos == args.train_tokens, (
        f"Stream exhausted early: val={val_pos}, train={train_pos}"
    )

    meta = {
        "dataset": args.dataset,
        "subset": args.subset,
        "tokenizer": args.tokenizer,
        "vocab_size": int(tok.vocab_size),
        "bos_token_id": int(tok.bos_token_id) if tok.bos_token_id is not None else None,
        "eos_token_id": eos,
        "dtype": "uint16",
        "val_tokens": args.val_tokens,
        "train_tokens": args.train_tokens,
        "docs": docs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Done! Wrote {args.out}: {meta}", flush=True)


if __name__ == "__main__":
    main()
