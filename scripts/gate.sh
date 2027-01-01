#!/bin/bash
# Correctness gate of the exported models on this machine (ONNX Runtime with the operator library built here):
# each model runs its own recurrence over the 128 frames of each block and is compared frame by frame with the
# PyTorch reference (scripts/reference.sh): stage masks, the stage-1 flags W and update, block statistics, and the
# detections after the confidence filter (0.1) and NMS (0.45) ("identical" = same number and classes, boxes within
# 0.01 px, scores within 1e-4).
#   N1 dl_any_e03_esgg           against the reference of the method
#   M1 act_smlp_ffss_lffss_all   against the dense reference with the same weights
# Usage: bash scripts/gate.sh [MODEL_DIR] [GATE_DIR]      (defaults: models, gate)
# Environment (defaults): PY_EXPORT=python  RVT_BLOCKS=blocks  RVT_OPS_LIB=runtime/csrc/build/<machine>/librvt_ops.so
#   THREADS=2  MODELS="N1 M1"
# Output: GATE_DIR/gate_<model>_<block>.json; the line printed per block holds frames_dets_identical (of 128).
set -euo pipefail
MD=$(readlink -f "${1:-models}"); G=$(readlink -m "${2:-gate}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY_EXPORT:-python}
export RVT_BLOCKS=$(readlink -f "${RVT_BLOCKS:-blocks}")
[ -n "${RVT_OPS_LIB:-}" ] && export RVT_OPS_LIB=$(readlink -f "$RVT_OPS_LIB")
cd "$ROOT/runtime"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
for m in ${MODELS:-N1 M1}; do
  case $m in
    N1) n=dl_any_e03_esgg; ref=ref_any_l1234_s10.03;;
    M1) n=act_smlp_ffss_lffss_all; ref=ref_dense_lnone_s1off;;
    *) echo "unknown model $m"; exit 2;;
  esac
  for blk in quiet busy typical; do
    echo "== $n $blk $(date +%T)"
    $PY runtime/gate_delta.py $n "$MD" "$G/ref/${ref}_$blk.npz" $blk "$G/gate_${n}_$blk.json" --threads ${THREADS:-2} \
      | grep "^{" | cut -c1-600
  done
done
