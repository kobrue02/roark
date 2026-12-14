# RoArk: Not Every Channel Deserves a Gate

Code, Hopper Triton kernels, scaling scripts, benchmarks, and LaTeX paper draft for **RoArk** (*Reduced-Ornament Ark*), which replaces dense $O(d^2)$ per-channel output gating (`g_proj`) in selective-retention hybrids ([Ark](https://github.com/goombalab/ark)) and linear attention (GLA) with an $O(d \cdot H)$ **scalar head valve**.

## Core Idea

Under grouped-query attention, Ark's dense channel-wise output gate `g_proj` consumes **8.4–8.6% of all non-embedding parameters** (`25.2M` at 400M → `183.5M` at 2B) — more than **2×** all key and value projections combined — even though sparse softmax handles exact retrieval and SwiGLU already applies a $2.75\times$ wider channel-wise gate immediately after attention.

Replacing `g_proj` with a single learned scalar gate per attention head (`64×–128×` fewer gate parameters: `0.39M` at 400M, `0.88M` at 800M, `1.43M` at 2B), packed into `input_proj` and fused into a single Hopper Triton `RMSNorm + headwise gate` kernel, yields two configurations:

- **`RoArk`** (flagship): reinvests the freed 25M–182M gate parameters into $+11\text{--}13\%$ wider SwiGLU layers at $\le$ Ark's total parameter count.
- **`RoArk-Lite`**: keeps SwiGLU width fixed, trimming `24.8M` (400M) to `182.1M` (2B) parameters for maximum throughput.

## Key Results (SlimPajama-627B, Apples-to-Apples)

- **400M × 15B (`T=2048`):** `RoArk` (`365.4M`) reaches **`2.3460`** val loss (`−0.0172` nats ahead of matched `Ark` at 11.3B tokens), **`32.5%`** LAMBADA (`36.3` ppl), and **`44.2%`** 5-task average (`+1.0` pt over published Ark with 8.6M fewer parameters). `RoArk-Lite` (`341.8M`, `−24.8M` params) reaches `43.7%` 5-Avg (`+0.5` over published Ark) while training `+3.1%` faster.
- **800M × 32B (`T=4096`):** Both `RoArk` (`751.5M`, `−0.0115` nats @ 29.4B, `+2.5%` faster training) and `RoArk (−LoRA)` (`750.9M`, `−0.0111` nats @ 26.2B) pull decisively ahead of `Ark` (`757.7M`) with `6.2M–6.7M` fewer parameters.
- **Pure Linear Attention (`400M GLA`, 0% KV):** `GLA + Valve` (`398.7M`) beats standard `GLA` (`399.8M`) by `−0.0108` nats (`2.5500` vs. `2.5608`) and improves zero-shot 5-Avg, FDA, and SQuAD with `1.2M` fewer parameters.
- **H100 Long-Context Decoding (`2B`, 4K–64K, CUDA graphs, `batch=8`, 10% KV):** `RoArk-Lite-2B` decodes at **`2,622 tok/s`** at 64K (**`+5.5%` faster than `Ark-2B`** `2,487 tok/s`, **`20.9×` faster than `FoX-2B`** full attention `126 tok/s`); `RoArk-2B` matches `Ark-2B` (`2,463 tok/s`, `19.6×` over `FoX-2B`).

## Repository Layout

```text
roark/
├── paper/                          # LaTeX source, TikZ/PGFPlots figures, and compiled PDF
│   ├── main.tex
│   ├── main.pdf
│   ├── references.bib
│   ├── Makefile
│   └── figures/
│       ├── fig_arch.tex            # RoArk scalar head valve architecture diagram
│       ├── fig_param_scaling.tex   # Gate parameter audit & reinvested SwiGLU width (400M/800M/2B)
│       ├── fig_loss_scaling.tex    # SlimPajama-627B validation loss curves (400M & 800M)
│       └── fig_valve_mech.tex      # Mechanistic valve activation across needle/haystack/query spans
├── patches/                        # Minimal diff & patch scripts on top of goombalab/ark
│   ├── roark_fla.patch             # Exact git diff vs. goombalab/ark@7b07cdf (9 files, +327/-9)
│   ├── patch_ark_fla.py            # Adds scalar head valve & lin_qk_bias options to Ark
│   ├── patch_fuse_headwise_valve.py# Packs g_head_proj into input_proj + fused Triton fwd/bwd/decode
│   └── patch_gla_fla.py            # Adds scalar head valve support to GLA
├── scripts/                        # Training, evaluation, analysis, and benchmarking
│   ├── prepare_dataset.py          # Streaming SlimPajama-627B uint16 pre-tokenizer
│   ├── train_ark_ddp.py            # DDP / FSDP2 trainer with ChunkedPrefetchLoader
│   ├── eval_ark_harness.py         # lm-eval + Based (SWDE/FDA/SQuAD) + RULER NIAH-1/2/3
│   ├── analyze_valve.py            # Dense gate variance decomposition & scalar valve probe
│   ├── bench_decode.py             # H100 4K-64K CUDA-graph decode & training benchmark
│   ├── bench_speed.py              # Micro-benchmark helper
│   ├── export_ckpt_to_hf.py        # Checkpoint -> HuggingFace exporter
│   └── compare_evals.py            # Evaluation summary comparator
├── slurm/                          # Multi-node H100 Slurm launch recipes (400M / 800M / 2B)
├── tests/
│   └── test_headwise_fusion.py     # Forward/backward/decode numerical parity test (~1e-6 FP32)
└── results/
    └── decode_and_speed_bench_fused.json
```

## Quick Start

### 1. Apply RoArk onto `goombalab/ark`

```bash
git clone https://github.com/goombalab/ark.git ark_fla
cd ark_fla
git checkout 7b07cdf
git apply /path/to/roark/patches/roark_fla.patch
```

Verify the fused Hopper Triton scalar head valve kernel against the eager PyTorch reference:

```bash
python /path/to/roark/tests/test_headwise_fusion.py
```

### 2. Pre-tokenize SlimPajama-627B

```bash
python scripts/prepare_dataset.py \
  --out data/slimpajama_32b \
  --dataset cerebras-archive/SlimPajama-627B \
  --subset default \
  --tokenizer fla-hub/transformer-1.3B-100B \
  --train-tokens 32000000000 \
  --val-tokens 20000000
```

### 3. Train, Evaluate, and Benchmark

See [`slurm/`](slurm/) for the exact paper-parity 400M (`4× H100`), 800M (`8× H100`), and 2B (`16× H100` FSDP2) launch commands, or run directly inside `ark_fla`:

```bash
# Train 400M RoArk on 4x H100
torchrun --standalone --nproc_per_node=4 scripts/train_ark_ddp.py \
  --variant roark_400m \
  --data data/slimpajama_32b \
  --run-name roark400m_sp \
  --tokens 15000000000 --seq-len 2048 --untied-embeddings

# Export, evaluate (lm-eval + Based + RULER NIAH), and probe the scalar valve
python scripts/export_ckpt_to_hf.py --run-dir runs_400m_sp/roark400m_sp/seed0 --dtype bfloat16
python scripts/eval_ark_harness.py --hf-dir runs_400m_sp/roark400m_sp/seed0/hf --include-recall
python scripts/analyze_valve.py --hf-dir runs_400m_sp/roark400m_sp/seed0/hf

# Replicate H100 4K-64K CUDA-graph decode benchmark (2B)
python scripts/bench_decode.py --out results/decode_bench.json
```

### 4. Build the Paper

```bash
cd paper
tectonic main.tex
```

## Acknowledgments

Built directly on [Ark (`goombalab/ark`)](https://github.com/goombalab/ark) (*Not Every Token Deserves Softmax*, Bick et al., 2026) and [Flash Linear Attention (`fla`)](https://github.com/fla-org/flash-linear-attention).
