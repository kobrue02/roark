#!/bin/bash
#SBATCH --job-name=prep-sp32b
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/%x-%j.out
# Pre-tokenize 32B (or custom) tokens from cerebras-archive/SlimPajama-627B using
# goombalab/ark's exact 32K Llama tokenizer (fla-hub/transformer-1.3B-100B).
# Serves BOTH paper-exact 400M x 15B and 800M x 32B runs!
#
# Usage:
#   sbatch slurm/prep_slimpajama_32b.sh [out_dir] [train_tokens] [val_tokens]
#   # Example for 2B (50B): sbatch --job-name=prep-sp50b --time=09:00:00 slurm/prep_slimpajama_32b.sh data/slimpajama_50b 50000000000 20000000
set -euo pipefail
REPO_DIR="${ROARK_DIR:-$PWD}"
mkdir -p "$REPO_DIR/slurm"
cd "$REPO_DIR"
OUT="${1:-$REPO_DIR/data/slimpajama_32b}"
TRAIN_TOKS="${2:-32000000000}"
VAL_TOKS="${3:-20000000}"
export TOKENIZERS_PARALLELISM=true
echo "=== Preparing SlimPajama-627B (fla-hub/transformer-1.3B-100B 32K): $TRAIN_TOKS train + $VAL_TOKS val -> $OUT ($(date +%T)) ==="
python scripts/prepare_dataset.py \
  --out "$OUT" \
  --dataset cerebras-archive/SlimPajama-627B \
  --subset default \
  --tokenizer fla-hub/transformer-1.3B-100B \
  --train-tokens "$TRAIN_TOKS" \
  --val-tokens "$VAL_TOKS" \
  --batch-docs 2048
echo "=== Done preparing $OUT ($(date +%T)) ==="
