#!/bin/bash
#SBATCH --job-name=ark400sp
#SBATCH --partition=gpu_h100
#SBATCH --exclude=uc3n081
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=22:00:00
#SBATCH --output=slurm/%x-%j.out
# Exact Ark paper 400M recipe (Table 1 & 17, run_launcher.sh):
#   - SlimPajama-627B, 32K Llama tokenizer (fla-hub/transformer-1.3B-100B), untied embeddings
#   - 15B tokens, T=2048, global batch 256 seqs (524,288 tok/step, 28,610 steps)
#   - AdamW lr=4e-4, eps=1e-15, betas=(0.9,0.95), wd=0.1, cosine->0.1x, 1,024 warmup
#
# Usage:
#   sbatch --job-name=sp400_ark   run_400m_sp.sh ark_400m        ark400m_sp
#   sbatch --job-name=sp400_roark run_400m_sp.sh roark_400m      roark400m_sp
#   sbatch --job-name=sp400_rpure run_400m_sp.sh roark_400m_pure roark400m_pure_sp
set -euo pipefail
cd "$HOME/ark_fla"
VARIANT="$1"; RUN="$2"; shift 2
mkdir -p slurm
export TOKENIZERS_PARALLELISM=false
echo "=== $RUN ($VARIANT) SlimPajama 15B on $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1) $(date +%T) ==="
.venv/bin/torchrun --standalone --nproc_per_node=4 train_ark_ddp.py \
  --variant "$VARIANT" \
  --data "${DATA_DIR:-data/slimpajama_32b}" \
  --run-name "$RUN" \
  --out-dir runs_400m_sp \
  --tokens 15000000000 \
  --seq-len 2048 \
  --micro-batch-size 8 \
  --grad-accum 8 \
  --lr 4e-4 \
  --eps 1e-15 \
  --weight-decay 0.1 \
  --warmup-steps 1024 \
  --untied-embeddings \
  --wandb \
  --wandb-project "${WANDB_PROJECT:-roark-400m-sp}" \
  "$@"
echo "=== done $RUN $(date +%T) ==="
