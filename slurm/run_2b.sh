#!/bin/bash
#SBATCH --job-name=ark2b
#SBATCH --partition=gpu_h100
#SBATCH --exclude=uc3n081
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=70:00:00
#SBATCH --output=slurm/%x-%j.out
# Exact Ark paper 2B architecture (configs/ark_2B_lora64.json) on 4x4 = 16x H100 FSDP2:
#   - SlimPajama-627B, 32K Llama tokenizer (fla-hub/transformer-1.3B-100B), untied embeddings
#   - T=8192, global batch 256 seqs (2,097,152 tok/step), AdamW lr=2e-4, eps=1e-15
#
# Usage:
#   sbatch --job-name=a2b_ark   run_2b.sh ark_2b        ark2b_sp
#   sbatch --job-name=a2b_roark run_2b.sh roark_2b      roark2b_sp
#   sbatch --job-name=a2b_rpure run_2b.sh roark_2b_pure roark2b_pure_sp
set -euo pipefail
cd "$HOME/ark_fla"
VARIANT="$1"; RUN="$2"; shift 2
mkdir -p slurm

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
export MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))

echo "=== $RUN ($VARIANT) SlimPajama 2B on ${SLURM_NNODES}x4 H100 FSDP2 (master=$MASTER_ADDR:$MASTER_PORT) $(date +%T) ==="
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
      --data "${DATA_DIR:-data/slimpajama_50b}" \
      --run-name "$2" \
      --out-dir runs_2b \
      --tokens 50000000000 \
      --seq-len 8192 \
      --micro-batch-size 2 \
      --grad-accum 8 \
      --lr 2e-4 \
      --eps 1e-15 \
      --weight-decay 0.1 \
      --warmup-steps 2048 \
      --untied-embeddings \
      --grad-checkpoint \
      --fsdp \
      --eval-every 1000 \
      --ckpt-every 500 \
      --wandb \
      --wandb-project "${WANDB_PROJECT:-roark-2b-sp}" \
      "${@:3}"
' _ "$VARIANT" "$RUN" "$@"
echo "=== done $RUN $(date +%T) ==="
