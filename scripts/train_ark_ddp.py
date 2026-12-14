"""Multi-GPU / multi-node DDP & FSDP2 trainer for 400M / 800M / 2B Ark and RoArk.

Uses goombalab/ark's native Hopper SM90 Triton kernels.
Backwards-compatible with all 400M CLI flags while adding:
  - Param-matched 800M (24L, d=1536, 24H/6KVH) and 2B (28L, d=2560, 20H/4KVH) configs
  - --grad-checkpoint (non-reentrant activation checkpointing for 800M/2B long contexts)
  - --fsdp (PyTorch FSDP2 fully_shard with BF16 params / FP32 grad reduce for 2B)
  - --target-budget override
  - Automatic HF export (<run_dir>/hf) at end of training for lm-eval + NIAH harness
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import fla.models.ark  # noqa: F401
import fla.models.gla  # noqa: F401
from fla.models.ark import ArkConfig, ArkForCausalLM
from fla.models.ark.modeling_ark import ArkBlock
from fla.models.gla import GLAConfig, GLAForCausalLM
from fla.models.gla.modeling_gla import GLABlock

ALL_VARIANTS = [
    "ark_400m",
    "roark_400m",
    "roark_400m_pure",
    "roark_400m_nogate_mlp",
    "roark_400m_noreinvest",
    "gla_400m",
    "rogla_400m",
    "ark_800m",
    "roark_800m",
    "roark_800m_pure",
    "ark_2b",
    "roark_2b",
    "roark_2b_pure",
]


def build_config(
    variant: str,
    vocab_size: int,
    target_budget: float | None = None,
    tie_word_embeddings: bool = True,
):
    cfg_dir = Path(__file__).parent / "configs"

    if variant in ("gla_400m", "rogla_400m"):
        base = json.loads((cfg_dir / "gla_400M.json").read_text())
        base["vocab_size"] = vocab_size
        base["tie_word_embeddings"] = tie_word_embeddings
        base["max_position_embeddings"] = 4096
        if variant == "gla_400m":
            overrides = {}
        else:  # rogla_400m: drop dense g_proj, add scalar head valve, widen SwiGLU (<= params)
            overrides = {
                "use_output_gate": False,
                "headwise_output_gate": True,
                "intermediate_size": 3136,
            }
        return GLAConfig(**{**base, **overrides})

    if variant in ("ark_400m", "roark_400m", "roark_400m_pure", "roark_400m_nogate_mlp", "roark_400m_noreinvest"):
        base = json.loads((cfg_dir / "ark_400M_lora64.json").read_text())
        base["vocab_size"] = vocab_size
        base["tie_word_embeddings"] = tie_word_embeddings
        base["max_position_embeddings"] = 4096
        if variant == "ark_400m":
            overrides = {}
        elif variant == "roark_400m":
            # 351.35M tied / 365.42M untied (+11.4% SwiGLU width: 2816 -> 3136)
            overrides = {
                "use_output_gate": False,
                "headwise_output_gate": True,
                "intermediate_size": 3136,
            }
        elif variant == "roark_400m_pure":
            # 350.99M tied / 365.06M untied (+13.6% SwiGLU width: 2816 -> 3200)
            overrides = {
                "use_output_gate": False,
                "lora_rank_q": 0,
                "lora_rank_k": 0,
                "headwise_output_gate": True,
                "lin_qk_bias": True,
                "intermediate_size": 3200,
            }
        elif variant == "roark_400m_nogate_mlp":
            # Gating Paradox ablation: delete g_proj completely (no valve), reinvest into SwiGLU d_ff=3136
            overrides = {
                "use_output_gate": False,
                "headwise_output_gate": False,
                "intermediate_size": 3136,
            }
        else:  # roark_400m_noreinvest
            # Simplification-only ablation: scalar head valve, NO SwiGLU widening (~24.8M fewer params)
            overrides = {
                "use_output_gate": False,
                "headwise_output_gate": True,
            }

    elif variant in ("ark_800m", "roark_800m", "roark_800m_pure"):
        base = json.loads((cfg_dir / "ark_400M_lora64.json").read_text())
        base.update(
            {
                "vocab_size": vocab_size,
                "tie_word_embeddings": tie_word_embeddings,
                "hidden_size": 1536,
                "num_hidden_layers": 24,
                "num_heads": 24,
                "num_kv_heads": 6,
                "num_state_heads": 6,
                "head_qk_dim": 64,
                "head_v_dim": 64,
                "max_position_embeddings": 8192,
                "target_budget": 0.9,
            }
        )
        if variant == "ark_800m":
            # 736.55M total (659.36M non-emb), default d_ff=4096
            overrides = {}
        elif variant == "roark_800m":
            # 730.36M <= 736.55M vanilla Ark (+10.9% SwiGLU width: 4096 -> 4544)
            overrides = {
                "use_output_gate": False,
                "headwise_output_gate": True,
                "intermediate_size": 4544,
            }
        else:  # roark_800m_pure
            # 729.82M <= 736.55M vanilla Ark (+12.5% SwiGLU width: 4096 -> 4608)
            overrides = {
                "use_output_gate": False,
                "lora_rank_q": 0,
                "lora_rank_k": 0,
                "headwise_output_gate": True,
                "lin_qk_bias": True,
                "intermediate_size": 4608,
            }

    elif variant in ("ark_2b", "roark_2b", "roark_2b_pure"):
        base = json.loads((cfg_dir / "ark_2B_lora64.json").read_text())
        base["vocab_size"] = vocab_size
        base["tie_word_embeddings"] = tie_word_embeddings
        base["max_position_embeddings"] = 16384
        if variant == "ark_2b":
            # 2254.33M total (2125.68M non-emb), default d_ff=6912
            overrides = {}
        elif variant == "roark_2b":
            # 2251.18M <= 2254.33M vanilla Ark (+12.0% SwiGLU width: 6912 -> 7744)
            overrides = {
                "use_output_gate": False,
                "headwise_output_gate": True,
                "intermediate_size": 7744,
            }
        else:  # roark_2b_pure
            # 2250.35M <= 2254.33M vanilla Ark (+13.0% SwiGLU width: 6912 -> 7808)
            overrides = {
                "use_output_gate": False,
                "lora_rank_q": 0,
                "lora_rank_k": 0,
                "headwise_output_gate": True,
                "lin_qk_bias": True,
                "intermediate_size": 7808,
            }
    else:
        raise ValueError(f"Unknown variant: {variant}")

    merged = {**base, **overrides}
    if target_budget is not None:
        merged["target_budget"] = float(target_budget)
    return ArkConfig(**merged)


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            getattr(p, "_no_weight_decay", False)
            or p.ndim < 2
            or name.endswith(".bias")
            or "norm" in name
            or "router_proj" in name
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=eps, fused=True)


def cosine_lr_factor(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    prog = min(1.0, (step - warmup) / max(total - warmup, 1))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def sample_batch(mm: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator) -> np.ndarray:
    max_start = len(mm) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    out = np.empty((batch_size, seq_len), dtype=np.int64)
    for i, s in enumerate(starts):
        out[i] = mm[int(s) : int(s) + seq_len]
    return out


class ChunkedPrefetchLoader:
    """Sequential-burst Lustre-friendly memmap loader with background prefetching.

    Reads contiguous ~64 MB (32M uint16 tokens) blocks from `train.bin` at random
    block offsets (avoiding thousands of synchronous random 4 KB Lustre page faults)
    and prefetches `(batch_size, seq_len)` int64 tensors on a background thread.
    """

    def __init__(
        self,
        bin_path: Path,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
        chunk_tokens: int = 32_000_000,
        queue_size: int = 8,
    ) -> None:
        self.bin_path = bin_path
        self.total_tokens = bin_path.stat().st_size // 2
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = rng
        self.chunk_tokens = min(chunk_tokens, self.total_tokens)
        self._q: queue.Queue[torch.Tensor | BaseException] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _read_chunk(self, fd) -> np.ndarray:
        max_off = max(0, self.total_tokens - self.chunk_tokens)
        off = int(self.rng.integers(0, max_off + 1)) if max_off > 0 else 0
        fd.seek(off * 2)
        buf = np.fromfile(fd, dtype=np.uint16, count=self.chunk_tokens)
        return buf

    def _worker(self) -> None:
        try:
            with open(self.bin_path, "rb") as fd:
                chunk = self._read_chunk(fd)
                n_seqs = len(chunk) // self.seq_len
                order = self.rng.permutation(n_seqs)
                pos = 0
                while not self._stop.is_set():
                    if pos + self.batch_size > n_seqs:
                        chunk = self._read_chunk(fd)
                        n_seqs = len(chunk) // self.seq_len
                        order = self.rng.permutation(n_seqs)
                        pos = 0
                    idx = order[pos : pos + self.batch_size]
                    pos += self.batch_size
                    # Slice contiguous sequences in RAM (zero Lustre I/O)
                    batch = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
                    for i, k in enumerate(idx):
                        s = int(k) * self.seq_len
                        batch[i] = chunk[s : s + self.seq_len]
                    t = torch.from_numpy(batch)
                    while not self._stop.is_set():
                        try:
                            self._q.put(t, timeout=0.2)
                            break
                        except queue.Full:
                            continue
        except BaseException as exc:
            self._q.put(exc)

    def next_batch(self) -> torch.Tensor:
        item = self._q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


@torch.no_grad()
def evaluate_memmap(
    eval_model: torch.nn.Module,
    val_mm: np.memmap,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    device: torch.device,
) -> tuple[float, float]:
    eval_model.eval()
    total_loss = 0.0
    used = 0
    for i in range(n_batches):
        base = i * batch_size * seq_len
        if base + batch_size * seq_len > len(val_mm):
            break
        block = np.asarray(val_mm[base : base + batch_size * seq_len], dtype=np.int64).reshape(batch_size, seq_len)
        x = torch.from_numpy(block).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = eval_model(input_ids=x, labels=x, use_cache=False)
        total_loss += float(out.loss.item())
        used += 1
    eval_model.train()
    mean_loss = total_loss / max(used, 1)
    return mean_loss, math.exp(min(mean_loss, 20.0))


@torch.no_grad()
def evaluate_passkey(
    eval_model: torch.nn.Module,
    tok_name: str,
    context_lens: list[int],
    n_trials: int,
    device: torch.device,
) -> dict[str, float]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tok_name, use_fast=True)
    rng = np.random.default_rng(12345)
    filler = tok.encode(
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ",
        add_special_tokens=False,
    )
    eval_model.eval()
    results = {}
    for ctx_len in context_lens:
        em_hits, tok_hits, tok_total = 0, 0, 0
        for _ in range(n_trials):
            code = f"{int(rng.integers(10000, 99999))}"
            needle = tok.encode(f"The secret passkey is {code}. Remember it. ", add_special_tokens=False)
            query = tok.encode("What is the secret passkey? The secret passkey is ", add_special_tokens=False)
            answer = tok.encode(code, add_special_tokens=False)

            budget = max(ctx_len - len(needle) - len(query) - len(answer), 16)
            pad_toks = (filler * ((budget // len(filler)) + 2))[:budget]
            ins = int(rng.integers(0, max(len(pad_toks) - 1, 1)))
            prompt = pad_toks[:ins] + needle + pad_toks[ins:] + query
            full = prompt + answer
            x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = eval_model(input_ids=x, use_cache=False)
            pred = out.logits[0, len(prompt) - 1 : len(prompt) - 1 + len(answer)].argmax(dim=-1).cpu().tolist()
            if pred == answer:
                em_hits += 1
            tok_hits += sum(int(p == a) for p, a in zip(pred, answer))
            tok_total += len(answer)
        results[f"passkey_{ctx_len}_em"] = round(em_hits / n_trials, 4)
        results[f"passkey_{ctx_len}_tok"] = round(tok_hits / max(tok_total, 1), 4)
    eval_model.train()
    return results


def save_checkpoint(
    ckpt_path: Path,
    step: int,
    raw_model: ArkForCausalLM,
    opt: torch.optim.Optimizer,
    use_fsdp: bool,
    is_main: bool,
) -> None:
    if use_fsdp:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
            get_optimizer_state_dict,
        )

        opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
        msd = get_model_state_dict(raw_model, options=opts)
        osd = get_optimizer_state_dict(raw_model, opt, options=opts)
        if is_main:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"step": step, "model": msd, "opt": osd}, tmp)
            tmp.replace(ckpt_path)
    elif is_main:
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"step": step, "model": raw_model.state_dict(), "opt": opt.state_dict()}, tmp)
        tmp.replace(ckpt_path)


def load_checkpoint(
    ckpt_path: Path,
    raw_model: ArkForCausalLM,
    opt: torch.optim.Optimizer,
    device: torch.device,
    use_fsdp: bool,
) -> int:
    if use_fsdp:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            set_model_state_dict,
            set_optimizer_state_dict,
        )

        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        opts = StateDictOptions(full_state_dict=True, broadcast_from_rank0=False)
        set_model_state_dict(raw_model, st["model"], options=opts)
        set_optimizer_state_dict(raw_model, opt, st["opt"], options=opts)
        return int(st["step"])
    st = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    return int(st["step"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=ALL_VARIANTS)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("runs_400m"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--tokens", type=int, default=10_000_000_000)
    ap.add_argument("--micro-batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=1024)
    ap.add_argument("--target-budget", type=float, default=None)
    ap.add_argument("--untied-embeddings", action="store_true", help="Untie input/output embeddings (matches goombalab/ark paper configs)")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--fsdp", action="store_true")
    ap.add_argument("--no-export-hf", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--val-batches", type=int, default=16)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="roark-400m")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = rank == 0

    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.set_float32_matmul_precision("high")

    meta = json.loads((args.data / "meta.json").read_text())
    vocab_size = int(meta["vocab_size"])
    train_bin = args.data / "train.bin"
    val_mm = np.memmap(args.data / "val.bin", dtype=np.uint16, mode="r")

    torch.manual_seed(args.seed)
    cfg = build_config(
        args.variant,
        vocab_size,
        target_budget=args.target_budget,
        tie_word_embeddings=not args.untied_embeddings,
    )
    is_ark = isinstance(cfg, ArkConfig)
    raw_model = (ArkForCausalLM(cfg) if is_ark else GLAForCausalLM(cfg)).to(device).train()
    nparams = sum(p.numel() for p in raw_model.parameters())
    emb_params = raw_model.model.embeddings.weight.numel() + (0 if cfg.tie_word_embeddings else raw_model.lm_head.weight.numel())

    if args.grad_checkpoint:
        raw_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    use_fsdp = bool(args.fsdp and world_size > 1)
    if use_fsdp:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for layer in raw_model.model.layers:
            assert isinstance(layer, (ArkBlock, GLABlock))
            fully_shard(layer, mp_policy=mp_policy)
        fully_shard(raw_model, mp_policy=mp_policy)
        model: torch.nn.Module = raw_model
    elif world_size > 1:
        model = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False)
    else:
        model = raw_model

    opt = build_optimizer(raw_model, args.lr, args.weight_decay, eps=args.eps)

    toks_per_step = args.micro_batch_size * args.grad_accum * world_size * args.seq_len
    total_steps = max(1, args.tokens // toks_per_step)

    out_dir = args.out_dir / args.run_name / f"seed{args.seed}"
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_pretrained(out_dir)
        (out_dir / "args.json").write_text(
            json.dumps(
                {
                    **vars(args),
                    "data": str(args.data),
                    "out_dir": str(args.out_dir),
                    "nparams": nparams,
                    "non_emb_params": nparams - emb_params,
                    "world_size": world_size,
                    "toks_per_step": toks_per_step,
                    "total_steps": total_steps,
                },
                indent=2,
            )
        )
        mode_str = "FSDP2" if use_fsdp else ("DDP" if world_size > 1 else "1GPU")
        print(
            f"=== {args.run_name} ({args.variant}, {mode_str}, gc={args.grad_checkpoint}) | "
            f"{nparams/1e6:.2f}M total ({(nparams-emb_params)/1e6:.2f}M non-emb) | "
            f"{args.tokens/1e9:.2f}B tok ({args.tokens/nparams:.1f}x total / {args.tokens/(nparams-emb_params):.1f}x non-emb) | "
            f"T={args.seq_len}, world={world_size}, {toks_per_step:,} tok/step, {total_steps:,} steps ===",
            flush=True,
        )

    wb = None
    if is_main and args.wandb:
        try:
            import wandb

            wb = wandb.init(
                project=args.wandb_project,
                name=args.run_name,
                config={**vars(args), "nparams": nparams},
                settings=wandb.Settings(init_timeout=120),
            )
        except Exception as exc:
            print(f"[warn] wandb.init failed ({exc}); continuing with local log.jsonl only", flush=True)
            wb = None

    ckpt_path = out_dir / "ckpt.pt"
    start_step = 0
    rng = np.random.default_rng(args.seed + 1000 * rank)
    if ckpt_path.exists():
        start_step = load_checkpoint(ckpt_path, raw_model, opt, device, use_fsdp)
        rng = np.random.default_rng(args.seed + 1000 * rank + 100_000 * start_step)
        if is_main:
            print(f"Resumed from step {start_step}", flush=True)

    log_f = open(out_dir / "log.jsonl", "a" if start_step else "w") if is_main else None
    loader = ChunkedPrefetchLoader(train_bin, args.micro_batch_size, args.seq_len, rng)
    t0 = time.time()
    tokens_done = start_step * toks_per_step

    def log_rec(rec: dict) -> None:
        if not is_main:
            return
        assert log_f is not None
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if wb is not None:
            wb.log(rec, step=rec["step"])

    for step in range(start_step + 1, total_steps + 1):
        lr_cur = args.lr * cosine_lr_factor(step - 1, args.warmup_steps, total_steps, args.min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = lr_cur

        ntp_sum = 0.0
        aux_sum = 0.0
        for m in range(args.grad_accum):
            x = loader.next_batch().to(device, non_blocking=True)
            is_last = m == args.grad_accum - 1
            if use_fsdp:
                model.set_requires_gradient_sync(is_last)
                sync_ctx = nullcontext()
            elif world_size > 1 and not is_last:
                sync_ctx = model.no_sync()
            else:
                sync_ctx = nullcontext()

            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if is_ark:
                        out = model(input_ids=x, labels=x, use_cache=False, flush_and_update_lambda=is_last)
                        ntp = out.loss
                        aux = out.aux_loss
                    else:
                        out = model(input_ids=x, labels=x, use_cache=False)
                        ntp = out.loss
                        aux = None
                    loss = (ntp + aux) / args.grad_accum if aux is not None else ntp / args.grad_accum
                loss.backward()
            ntp_sum += float(ntp.item()) / args.grad_accum
            if aux is not None:
                aux_sum += float(aux.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens_done += toks_per_step

        if step % args.log_every == 0 or step == 1:
            if world_size > 1:
                stats_t = torch.tensor([ntp_sum, aux_sum], device=device)
                dist.all_reduce(stats_t, op=dist.ReduceOp.AVG)
                ntp_avg, aux_avg = float(stats_t[0].item()), float(stats_t[1].item())
            else:
                ntp_avg, aux_avg = ntp_sum, aux_sum
            if is_main:
                dt = time.time() - t0
                tok_s = (step - start_step) * toks_per_step / max(dt, 1e-6)
                kv_frac = (1.0 - float(raw_model.model._last_global_linear_frac.item())) if is_ark else 0.0
                lam = float(raw_model.model.budget_lambda.item()) if is_ark else 0.0
                rec = {
                    "step": step,
                    "tokens_M": round(tokens_done / 1e6, 2),
                    "lm_loss": round(ntp_avg, 4),
                    "ark_aux": round(aux_avg, 4),
                    "ark_kv_frac": round(kv_frac, 4),
                    "ark_lambda": round(lam, 4),
                    "lr": round(lr_cur, 6),
                    "tok_per_s": round(tok_s, 0),
                    "elapsed_s": round(dt, 1),
                }
                log_rec(rec)
                print(
                    f"step {step:6d}/{total_steps} ({tokens_done/1e9:.3f}B) lm={ntp_avg:.4f} aux={aux_avg:.4f} "
                    f"kv={kv_frac:.3f} lam={lam:.2f} {tok_s/1e3:.1f}k tok/s ({dt:.0f}s)",
                    flush=True,
                )

        if step % args.eval_every == 0 or step == total_steps:
            if world_size > 1:
                dist.barrier()
            # Under FSDP2 all ranks must participate in forward passes; under DDP only rank 0 evaluates.
            if use_fsdp or is_main:
                eval_bs = max(1, min(args.micro_batch_size, 8))
                vl, vp = evaluate_memmap(raw_model, val_mm, args.seq_len, eval_bs, args.val_batches, device)
                ev = {"step": step, "tokens_M": round(tokens_done / 1e6, 2), "val_loss": round(vl, 4), "val_ppl": round(vp, 2)}
                if step == total_steps:
                    eval_bs2 = max(1, min(args.micro_batch_size // 2, 4))
                    vl2, vp2 = evaluate_memmap(raw_model, val_mm, args.seq_len * 2, eval_bs2, args.val_batches, device)
                    ev["val_loss_2x"] = round(vl2, 4)
                    ev["val_ppl_2x"] = round(vp2, 2)
                    pk_lens = [args.seq_len // 4, args.seq_len // 2, args.seq_len, args.seq_len * 2]
                    pk = evaluate_passkey(raw_model, meta["tokenizer"], pk_lens, 50, device)
                    ev.update(pk)
                if is_main:
                    log_rec(ev)
                    print(f"  EVAL step {step}: {ev}", flush=True)
            if world_size > 1:
                dist.barrier()

        if step % args.ckpt_every == 0 or step == total_steps:
            save_checkpoint(ckpt_path, step, raw_model, opt, use_fsdp, is_main)
            if world_size > 1:
                dist.barrier()

    loader.close()
    if is_main and not args.no_export_hf and ckpt_path.exists():
        try:
            from export_ckpt_to_hf import export_run

            export_run(out_dir, dtype_str="bfloat16")
        except Exception as exc:
            print(f"[warn] auto HF export failed (checkpoint is safe at {ckpt_path}): {exc}", flush=True)

    if is_main:
        assert log_f is not None
        log_f.close()
        if wb is not None:
            wb.finish()
        print(f"=== FINISHED {args.run_name} ===", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
