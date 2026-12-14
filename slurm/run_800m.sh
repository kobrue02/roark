#!/bin/bash
#SBATCH --job-name=ark800m
#SBATCH --partition=gpu_h100
#SBATCH --exclude=uc3n081
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --output=slurm/%x-%j.out
# Exact Ark paper 800M recipe (Table 1 & 17, run_launcher.sh) on 2x4 = 8x H100:
#   - SlimPajama-627B, 32K Llama tokenizer (fla-hub/transformer-1.3B-100B), untied embeddings
#   - 32B tokens, T=4096, global batch 256 seqs (1,048,576 tok/step, 30,517 steps)
#   - AdamW lr=4e-4, eps=1e-15, betas=(0.9,0.95), wd=0.1, cosine->0.1x, 1,024 warmup
#
# Usage:
#   sbatch --job-name=a800_ark   run_800m.sh ark_800m        ark800m_sp
#   sbatch --job-name=a800_roark run_800m.sh roark_800m      roark800m_sp
#   sbatch --job-name=a800_rpure run_800m.sh roark_800m_pure roark800m_pure_sp
set -euo pipefail
cd "$HOME/ark_fla"
VARIANT="$1"; RUN="$2"; shift 2
mkdir -p slurm

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
export MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))

echo "=== $RUN ($VARIANT) SlimPajama 32B on ${SLURM_NNODES}x4 H100 (master=$MASTER_ADDR:$MASTER_PORT) $(date +%T) ==="
srun --kill-on-bad-exit=1 bash -c '
  set -euo pipefail
  cd "$HOME/ark_fla"
  .venv/bin/torchrun \
    --nnodes="$SLURM_NNODES" \
    --nproc_per_node=4 \
    --node_rank="$SLURM_NODEID" \
    --rdzv_id="$SLURM_JOB_ID" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    train_ark_ddp.py \
      --variant "$1" \
      --data "${DATA_DIR:-data/slimpajama_32b}" \
      --run-name "$2" \
      --out-dir runs_800m \
      --tokens 32000000000 \
      --seq-len 4096 \
      --micro-batch-size 4 \
      --grad-accum 8 \
      --lr 4e-4 \
      --eps 1e-15 \
      --weight-decay 0.1 \
      --warmup-steps 1024 \
      --untied-embeddings \
      --grad-checkpoint \
      --eval-every 1000 \
      --ckpt-every 1000 \
      --wandb \
      --wandb-project "${WANDB_PROJECT:-roark-800m-sp}" \
      "${@:3}"
' _ "$VARIANT" "$RUN" "$@"
echo "=== done $RUN $(date +%T) ==="
