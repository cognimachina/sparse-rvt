#!/bin/bash
# PyTorch side of the runtime check, for one checkpoint: the rest state (h*, c*) of the stage-1 LSTM (computed once,
# stored in the exported model, the same bits in the reference), and the reference outputs of the PyTorch model on
# the three blocks (128 frames each, zero state at frame 0, state carried): the method (any event in all stages,
# sparse LSTM with the stage-1 rule, eps_h 0.03) and, for the control model, the dense model with the same weights.
# Usage: bash scripts/reference.sh CKPT [OUT_DIR]      (OUT_DIR default: gate)
# Environment (defaults): PY_TORCH=python  RVT_BLOCKS=blocks  NUM_THREADS=2
# Output: OUT_DIR/rest_state.pt, OUT_DIR/ref/ref_any_l1234_s10.03_<block>.npz, OUT_DIR/ref/ref_dense_lnone_s1off_<block>.npz
set -euo pipefail
CK=$(readlink -f "$1"); OUT=$(readlink -m "${2:-gate}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY_TORCH:-python}
B=$(readlink -f "${RVT_BLOCKS:-blocks}")
mkdir -p "$OUT/ref"
cd "$ROOT/pytorch"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
[ -e "$OUT/rest_state.pt" ] || $PY tools/rest_state.py "$CK" "$OUT/rest_state.pt"
declare -A F=([quiet]=$B/gen1_pi_benchmark_128.npy [busy]=$B/gen1_pi_busy_block_128.npy [typical]=$B/gen1_pi_typical_block_128.npy)
for blk in quiet busy typical; do
  for spec in "any 1234 0.03" "dense none off"; do
    set -- $spec
    o=$OUT/ref/ref_$1_l$2_s1$3_$blk.npz
    [ -e "$o" ] && continue
    echo "== reference $spec $blk $(date +%T)"
    $PY tools/reference.py "$CK" $1 $2 $3 "${F[$blk]}" "$o" --rest "$OUT/rest_state.pt"
  done
done
