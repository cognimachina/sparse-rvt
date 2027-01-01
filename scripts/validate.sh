#!/bin/bash
# Evaluation of a checkpoint of RVT-T, RVT-S or RVT-B on the Gen1 validation or test split, dense or with the method.
# Usage: bash scripts/validate.sh NAME SIZE CKPT MODE
#   SIZE  tiny | small | base
#   MODE  dense  : the unchanged detector
#         method : attention, MLP and LSTM of all four stages only on the active tokens (at least 1 event); the
#                  stage-1 LSTM skips a token only when its 7 x 7 input window is empty and its state is at the rest
#                  state (eps_h 0.03)
# Environment (defaults): PY_TORCH=python  DATA=data/gen1  RUNS=runs  SPLIT=val|test (val)  CONF=0.001 (the
#   confidence threshold of the RVT authors' evaluation)  LIMIT=1.0 (share or number of batches; validation split only)  ACCEL=gpu|cpu (gpu)
#   THREADS=2 (CPU only)  WORKERS=4 (data loader workers of the evaluation)
# Output: $RUNS/val_NAME/run.log (val/AP or test/AP = mAP, AP_50, AP_75, AP_S, AP_M, AP_L)
set -uo pipefail
name=$1; size=$2; ck=$3; mode=$4
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY_TORCH:-python}
DATA=$(readlink -f "${DATA:-data/gen1}")
RUNS=$(readlink -m "${RUNS:-runs}")
proto=(model.postprocess.confidence_threshold=${CONF:-0.001} hardware.num_workers.eval=${WORKERS:-4})
[ "${SPLIT:-val}" = test ] && proto+=(use_test_set=1)
[ "${ACCEL:-gpu}" = cpu ] && proto+=(+validation_accelerator=cpu +num_threads=${THREADS:-2})
case $size in
  tiny)  sz="model.backbone.embed_dim=32 model.fpn.depth=0.33" ;;
  small) sz="model.backbone.embed_dim=48 model.backbone.stage.attention.dim_head=24 model.fpn.depth=0.33" ;;
  base)  sz="model.backbone.embed_dim=64 model.backbone.stage.attention.dim_head=32 model.fpn.depth=0.67" ;;
  *) echo "bad size $size"; exit 2 ;;
esac
gk=(+gk_cap=80 +gk_level=1 +gk_thr=1 +gk_lower=propagate +gk_exec=padded)
case $mode in
  dense)  extra=(+run_variant=dense) ;;
  method) extra=(+run_variant=per_partition50_mlp +topk_on_cpu=true "${gk[@]}" +sparse_lstm_mask=active
                 "+sparse_lstm_stages=[1,2,3,4]" +sparse_lstm_skip=hold +s1_eps_h=0.03 +s1_w=pixel +s1_w_eps=0.0001
                 +allow_rule_mismatch=true) ;;
  *) echo "MODE must be dense or method"; exit 2 ;;
esac
out=$RUNS/val_$name
[ -e "$out/run.log" ] && { echo "$out/run.log exists: choose another name"; exit 4; }
[ -f "$ck" ] || { echo "no checkpoint $ck"; exit 2; }
mkdir -p "$out"; cd "$out"
ln -sfn "$(readlink -f "$ck")" "$out/ckpt_link.ckpt"
echo "$name size $size mode $mode split ${SPLIT:-val} conf ${CONF:-0.001} limit ${LIMIT:-1.0} accel ${ACCEL:-gpu}"
PYTHONPATH="$ROOT/pytorch" WANDB_MODE=disabled $PY -u "$ROOT/pytorch/evaluation/validate.py" "${extra[@]}" "${proto[@]}" \
  +model/maxvit_yolox=default dataset=gen1 dataset.path="$DATA" checkpoint="$out/ckpt_link.ckpt" $sz \
  model.backbone.partition_split_32=1 dataset.sequence_length=21 \
  +batch_size.train=8 +hardware.num_workers.train=1 +validation.limit_val_batches=${LIMIT:-1.0} +batch_hash_dir="$out" \
  > run.log 2>&1
rc=$?; grep -aE "Stage-1 rule|S1 rule counts|val/AP|test/AP" run.log | cut -c1-300
echo "rc $rc"; exit $rc
