# RoArk: Not Every Channel Deserves a Gate

Code, Hopper Triton kernels, scaling scripts, benchmarks, and LaTeX paper draft for **RoArk** (*Reduced-Ornament Ark*), which replaces dense $O(d^2)$ per-channel output gating (`g_proj`) in selective-retention hybrids ([Ark](https://github.com/goombalab/ark)) and linear attention (GLA) with an $O(d \cdot H)$ **scalar head gate**.

## Core Idea

Under grouped-query attention, Ark's dense channel-wise output gate `g_proj` consumes **8.4–8.6% of all non-embedding parameters** (`25.2M` at 400M → `183.5M` at 2B) — more than **2×** all key and value projections combined — even though sparse softmax handles exact retrieval and SwiGLU already applies a $2.75\times$ wider channel-wise gate right after attention.

Replacing `g_proj` with a single learned scalar gate per head (`64×–128×` fewer gate parameters), packed into `input_proj` and fused into a single Hopper Triton `RMSNorm + headwise gate` kernel, yields two drop-in variants:

- **`RoArk`** *(flagship)* — reinvests the freed 25M–182M gate parameters into $+11\text{--}13\%$ wider SwiGLU layers at $\le$ Ark's total parameter count.
- **`RoArk-Lite`** — keeps SwiGLU width fixed, cutting `24.8M` (400M) to `182.1M` (2B) parameters for maximum speed.

<p align="center">
  <img src="assets/architecture.png" alt="RoArk scalar head gate architecture vs Ark" width="96%">
</p>

## Key Results (SlimPajama-627B)

### Parameter Budget & Reinvested Capacity

<p align="center">
  <img src="assets/param_scaling.png" alt="Gate parameter budget and reinvested SwiGLU width across 400M, 800M, and 2B" width="96%">
</p>

### Validation Loss Scaling (400M × 15B & 800M × 32B)

<p align="center">
  <img src="assets/loss_scaling.png" alt="SlimPajama-627B validation loss curves across 400M and 800M" width="96%">
</p>

### H100 Long-Context Decoding & Training Throughput

<p align="center">
  <img src="assets/decode_scaling.png" alt="H100 2B 4K-64K CUDA-graph decode throughput and fused kernel training speed vs Ark" width="96%">
</p>

### Summary Table (400M SlimPajama-627B, 15B tokens, `T=2048`)

| Model | Params | Val Loss ↓ | LAMBADA acc (ppl ↓) | 5-Avg ↑ | 1× H100 Train |
| :--- | ---: | ---: | ---: | ---: | ---: |
| *Ark (published ref.)* | *374.0M* | *—* | *31.5 (46.5)* | *43.2* | *—* |
| **RoArk** *(flagship)* | **365.4M** | **2.3460** | **32.5 (36.3)** | **44.2** | **71.0k tok/s** (`+0.7%`) |
| **RoArk (−LoRA)** | **365.1M** | 2.3481 | 31.9 (**36.3**) | 43.7 | 68.2k tok/s |
| **RoArk-Lite** | **341.8M** | 2.3603 | 30.4 (40.8) | 43.7 | **72.8k tok/s** (`+3.2%`) |
| Ark (−Gate) | 365.0M | 2.3645 | 31.2 (39.2) | 44.5 | 66.8k tok/s |
| GLA (0% KV) | 399.8M | 2.5608 | 24.9 (71.9) | 42.2 | 91.0k tok/s |
| **GLA + Head Gate** (0% KV) | **398.7M** | **2.5500** | 23.9 (74.8) | **42.4** | 85.8k tok/s |

*(**800M × 32B SlimPajama (`T=4096`):** `RoArk` (`751.5M`) finishes at **`2.1525`** val loss / **`2.1332`** 2× extrap vs. `Ark` (`757.7M`) `2.1628` / `2.1437` (`−0.0103` nats, `+2.5%` faster training with `6.2M` fewer params); `RoArk (−LoRA)` is at `96%` and tracking `2.1534` @ 30.4B; 800M downstream evals and 2B × 50B runs are up next.)*

## Repository Layout

```text
roark/
├── assets/                         # Rendered figures used in this README
├── paper/                          # LaTeX source, TikZ/PGFPlots figures, and compiled PDF
│   ├── main.tex / main.pdf
│   ├── references.bib / Makefile
│   └── figures/                    # fig_arch, fig_param_scaling, fig_loss_scaling, fig_decode_scaling, fig_valve_mech
├── patches/                        # Minimal diff & patch scripts on top of goombalab/ark
│   ├── roark_fla.patch             # Exact git diff vs. goombalab/ark@7b07cdf (9 files, +327/-9)
│   ├── patch_ark_fla.py            # Adds scalar head gate & lin_qk_bias options to Ark
│   ├── patch_fuse_headwise_valve.py# Packs g_head_proj into input_proj + fused Triton fwd/bwd/decode
│   └── patch_gla_fla.py            # Adds scalar head gate support to GLA
├── scripts/                        # Training, evaluation, analysis, benchmarking, asset rendering
│   ├── prepare_dataset.py          # Streaming SlimPajama-627B uint16 pre-tokenizer
│   ├── train_ark_ddp.py            # DDP / FSDP2 trainer with ChunkedPrefetchLoader
│   ├── eval_ark_harness.py         # lm-eval + Based (SWDE/FDA/SQuAD) + RULER NIAH-1/2/3
│   ├── analyze_valve.py            # Dense gate variance decomposition & head gate probe
│   ├── bench_decode.py             # H100 4K-64K CUDA-graph decode & training benchmark
│   ├── render_assets.sh            # Regenerate assets/*.png from paper/figures/*.tex
│   └── export_ckpt_to_hf.py / bench_speed.py / compare_evals.py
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

See [`slurm/`](slurm/) for the exact paper-parity 400M (`4× H100`), 800M (`8× H100`), and 2B (`16× H100` FSDP2) recipes, or run directly inside `ark_fla`:

```bash
# Train 400M RoArk on 4x H100
torchrun --standalone --nproc_per_node=4 scripts/train_ark_ddp.py \
  --variant roark_400m \
  --data data/slimpajama_32b \
  --run-name roark400m_sp \
  --tokens 15000000000 --seq-len 2048 --untied-embeddings

# Export, evaluate (lm-eval + Based + RULER NIAH), and probe the head gate
python scripts/export_ckpt_to_hf.py --run-dir runs_400m_sp/roark400m_sp/seed0 --dtype bfloat16
python scripts/eval_ark_harness.py --hf-dir runs_400m_sp/roark400m_sp/seed0/hf --include-recall
python scripts/analyze_valve.py --hf-dir runs_400m_sp/roark400m_sp/seed0/hf

# Replicate H100 4K-64K CUDA-graph decode benchmark (2B)
python scripts/bench_decode.py --out results/decode_bench.json
```

### 4. Build the Paper & Regenerate README Plots

```bash
cd paper && tectonic main.tex
../scripts/render_assets.sh
```

## Acknowledgments

Built directly on [Ark (`goombalab/ark`)](https://github.com/goombalab/ark) (*Not Every Token Deserves Softmax*, Bick et al., 2026) and [Flash Linear Attention (`fla`)](https://github.com/fla-org/flash-linear-attention).
