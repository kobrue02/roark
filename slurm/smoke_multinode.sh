#!/bin/bash
#SBATCH --job-name=smoke-mn
#SBATCH --partition=gpu_h100
#SBATCH --exclude=uc3n081
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=00:15:00
#SBATCH --output=slurm/%x-%j.out
# Multi-node NCCL + DDP/FSDP2 + ckpt + HF-export smoke test (2 steps, cleans up after).
# Usage: sbatch --job-name=smoke_800m_2n smoke_multinode.sh roark_800m 4096 4 2 --grad-checkpoint
set -euo pipefail
cd "$HOME/ark_fla"
VARIANT="$1"; SEQ="$2"; MBS="$3"; GA="$4"; shift 4
RUN="smoke_${VARIANT}_${SLURM_JOB_ID}"
WORLD=$((SLURM_NNODES * 4))
TOKS=$((MBS * GA * WORLD * SEQ * 3))
mkdir -p slurm

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
export MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))

echo "=== SMOKE $RUN ($VARIANT, world=$WORLD, T=$SEQ, mbs=$MBS, ga=$GA, toks=$TOKS) master=$MASTER_ADDR:$MASTER_PORT $(date +%T) ==="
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
      --out-dir "${SMOKE_ROOT:-runs_smoke}" \
      --tokens "$3" \
      --seq-len "$4" \
      --micro-batch-size "$5" \
      --grad-accum "$6" \
      --lr 2e-4 \
      --eps 1e-15 \
      --warmup-steps 2 \
      --untied-embeddings \
      --log-every 1 \
      --eval-every 999999 \
      --val-batches 2 \
      --ckpt-every 2 \
      "${@:7}"
' _ "$VARIANT" "$RUN" "$TOKS" "$SEQ" "$MBS" "$GA" "$@"

SMOKE_ROOT="${SMOKE_ROOT:-runs_smoke}"
echo "=== Peak check & cleanup $SMOKE_ROOT/$RUN ($(date +%T)) ==="
ls -lh "$SMOKE_ROOT/$RUN/seed0/hf"
rm -rf "$SMOKE_ROOT/$RUN"
echo "=== SMOKE PASSED $RUN $(date +%T) ==="
