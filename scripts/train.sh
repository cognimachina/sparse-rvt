#!/bin/bash
# Fine-tuning of RVT-T, RVT-S or RVT-B with the method, from the published RVT weights (Gen1).
# Recipe: 20,000 optimizer steps, batch 4 x 2 accumulation steps, sequence length 21, mixed precision, AdamW,
# OneCycle with peak learning rate 2e-5 and 100 warm-up steps (pct_start 0.005). Attention and MLP of every stage
# work only on the active tokens (stage 1: at least 1 event in the 4 x 4 pixels of the token; stages 2 to 4: the token
# covers an active stage-1 token); the LSTM of stages 2 to 4 updates only the active tokens and holds the others
# (the stage-1 LSTM runs on every token during training). In-fit validation of 40 batches every 4,000 steps
# (monitoring only); the last checkpoint is used. The training is not seeded.
#
# Usage: bash scripts/train.sh SIZE INIT_CKPT NAME [STEPS]
#   SIZE       tiny | small | base
#   INIT_CKPT  the published RVT weights of that size (rvt-t.ckpt, rvt-s.ckpt, rvt-b.ckpt)
#   NAME       run name; the run goes to $RUNS/NAME (must not exist)
#   STEPS      optimizer steps, default 20000
# Environment (defaults): PY_TORCH=python  DATA=data/gen1  RUNS=runs  BATCH=4 ACCUM=2 SEQ=21 WORKERS=6 LR=2e-5
#   PCT=0.005 VAL_EVERY=4000 VAL_BATCHES=40 ACCEL=gpu PRECISION=16 (CPU smoke run: ACCEL=cpu PRECISION=32)
set -euo pipefail
SIZE=$1; INIT=$2; NAME=$3; STEPS=${4:-20000}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY_TORCH:-python}
DATA=$(readlink -f "${DATA:-data/gen1}")
RUNS=$(readlink -m "${RUNS:-runs}")
case $SIZE in tiny|small|base) ;; *) echo "SIZE must be tiny, small or base"; exit 2;; esac
[ -f "$INIT" ] || { echo "no checkpoint $INIT"; exit 2; }
[ -e "$RUNS/$NAME" ] && { echo "run folder $RUNS/$NAME exists: choose another name"; exit 4; }
mkdir -p "$RUNS/$NAME"
# Hydra does not accept "=" in an override value (Lightning's checkpoint names contain it): go through a link.
ln -sfn "$(readlink -f "$INIT")" "$RUNS/$NAME/init_weights.ckpt"
cd "$ROOT/pytorch"
echo "start $(date '+%F %T') size $SIZE init $INIT steps $STEPS"
WANDB_MODE=disabled $PY -u train.py model=rnndet dataset=gen1 dataset.path="$DATA" +experiment/gen1=$SIZE \
  hydra.run.dir="$RUNS/$NAME/hydra" \
  wandb.group_name=finetune wandb.artifact_name=init_weights wandb.artifact_local_file="$RUNS/$NAME/init_weights.ckpt" \
  wandb.resume_only_weights=true \
  finetune.variant=per_partition50_mlp finetune.csv_logger=true finetune.step_timing=true \
  finetune.log_dir="$RUNS" finetune.run_name=$NAME finetune.topk_on_cpu=true \
  finetune.accelerator=${ACCEL:-gpu} \
  finetune.gk_cap=80 finetune.gk_level=1 finetune.gk_thr=1 finetune.gk_lower=propagate finetune.gk_exec=padded \
  finetune.sparse_lstm.mask=active "finetune.sparse_lstm.stages=[2,3,4]" finetune.sparse_lstm.skip=hold \
  training.precision=${PRECISION:-16} \
  hardware.gpus=0 batch_size.train=${BATCH:-4} batch_size.eval=8 hardware.num_workers.train=${WORKERS:-6} \
  hardware.num_workers.eval=2 dataset.sequence_length=${SEQ:-21} training.accumulate_grad_batches=${ACCUM:-2} \
  training.max_steps=$STEPS training.lr_scheduler.total_steps=$STEPS training.learning_rate=${LR:-2e-5} \
  training.lr_scheduler.pct_start=${PCT:-0.005} \
  validation.check_val_every_n_epoch=null validation.val_check_interval=${VAL_EVERY:-4000} \
  validation.limit_val_batches=${VAL_BATCHES:-40} logging.train.log_every_n_steps=10
echo "end $(date '+%F %T')"
