#!/bin/bash
#SBATCH --job-name=ark-eval
#SBATCH --partition=dev_gpu_h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/%x-%j.out
# Export a trained checkpoint to HF format and run the full Ark paper eval suite:
#   - Zero-shot LM/commonsense: lambada_openai, piqa, hellaswag, winogrande, arc_easy, arc_challenge, boolq
#   - Recall benchmarks: squad_completion, swde, fda
#   - Multi-length RULER NIAH-1/2/3 at 1024 / 2048 / 4096 / 8192 (with StaticArkCache)
#
# Usage:
#   sbatch --job-name=ev_ark eval_ark.sh runs_400m/ark400m_vanilla/seed0 [extra eval_ark_harness.py args...]
set -euo pipefail
cd "$HOME/ark_fla"
RUN_DIR="$1"; shift
mkdir -p slurm
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_TRUST_REMOTE_CODE=1

echo "=== Exporting $RUN_DIR -> $RUN_DIR/hf ($(date +%T)) ==="
.venv/bin/python export_ckpt_to_hf.py --run-dir "$RUN_DIR" --dtype bfloat16

echo "=== Evaluating $RUN_DIR/hf on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1) ($(date +%T)) ==="
.venv/bin/python eval_ark_harness.py \
  --hf-dir "$RUN_DIR/hf" \
  --include-recall \
  --batch-size 16 \
  --niah-lengths 1024 2048 4096 8192 \
  --niah-trials 20 \
  "$@"

echo "=== Mechanistic valve probe on $RUN_DIR/hf ($(date +%T)) ==="
.venv/bin/python -c "import json; cfg=json.load(open('$RUN_DIR/hf/config.json')); exit(0 if cfg.get('model_type')=='ark' else 1)" \
  && .venv/bin/python analyze_valve.py --hf-dir "$RUN_DIR/hf" || echo "(skipped valve probe for non-ark model)"

echo "=== Done eval $RUN_DIR ($(date +%T)) ==="
