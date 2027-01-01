#!/bin/bash
# Export of the models of the Raspberry Pi measurements to ONNX (single frame, explicit recurrent state):
#   M0 dense.onnx                       dense RVT-T with the published weights, plain ONNX Runtime operators
#   M1 act_smlp_ffss_lffss_all.onnx     control: the fine-tuned weights, every token through the custom operators
#   N1 dl_any_e03_esgg.onnx             the method: any event in all stages, stage-1 rule (eps_h 0.03), event-driven
#                                       stage-1 convolution, sparse convolution in stage 2 (rvt.SparseDown) and in
#                                       stages 3 and 4 (rvt.PatchGather + MatMul)
# Each model with custom operators also gets a _debug.onnx (masks, flags, block statistics) for the gate, and an
# _export.json (operators, a 3-frame check against the PyTorch twins of the operators).
# Usage: bash scripts/export.sh FINETUNED_CKPT PUBLISHED_CKPT [OUT_DIR]     (OUT_DIR default: models)
# Environment (defaults): PY_EXPORT=python  RVT_BLOCKS=blocks  RVT_REST=gate/rest_state.pt (scripts/reference.sh)
#   RVT_OPS_LIB=runtime/csrc/build/<machine>/librvt_ops.so (needed for the 3-frame check)  MODELS="M0 M1 N1"
set -euo pipefail
FT=$(readlink -f "$1"); PUB=$(readlink -f "$2"); OUT=$(readlink -m "${3:-models}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY_EXPORT:-python}
export RVT_BLOCKS=$(readlink -f "${RVT_BLOCKS:-blocks}") RVT_REST=$(readlink -f "${RVT_REST:-gate/rest_state.pt}")
[ -n "${RVT_OPS_LIB:-}" ] && export RVT_OPS_LIB=$(readlink -f "$RVT_OPS_LIB")
mkdir -p "$OUT"
cd "$ROOT/runtime"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
for m in ${MODELS:-M0 M1 N1}; do
  case $m in
    M0) $PY runtime/export_onnx.py dense "$OUT" --ckpt "$PUB";;
    M1) $PY runtime/export_delta.py act_smlp_ffss_lffss_all "$FT" "$OUT";;
    N1) $PY runtime/export_delta.py dl_any_e03_esgg "$FT" "$OUT";;
    *) echo "unknown model $m"; exit 2;;
  esac
done
