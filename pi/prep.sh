#!/bin/bash
# Preparation on the Raspberry Pi 5 (no timing): build the operator library with the Pi's own compiler
# (runtime/csrc/build_ops.sh, -mcpu=cortex-a76), and dump all outputs of the debug model of the method on all 128
# frames of each block (4 threads, and 1 thread on the busy block), for the gate with the Pi's build. Then, on the
# machine with the references (scripts/reference.sh):
#   cd runtime && PYTHONPATH=. python runtime/compare_pi_delta.py ../runs/NAME/dump ../gate/ref ../gate/pi_vs_ref.json
# Usage: bash pi/prep.sh ORT_INCLUDE_DIR [NAME]    (ORT_INCLUDE_DIR: include folder of ONNX Runtime 1.32.0)
# Environment (defaults): RVT_PY=python3  RVT_MODELS=models  RVT_BLOCKS=blocks
set -u
INC=${1:?include folder of ONNX Runtime 1.32.0}; NAME=${2:-prep}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${RVT_PY:-python3}
M=$(readlink -f "${RVT_MODELS:-$ROOT/models}"); B=$(readlink -f "${RVT_BLOCKS:-$ROOT/blocks}")
export TMPDIR=$ROOT/tmp PYTHONDONTWRITEBYTECODE=1
O=$ROOT/runs/$NAME
mkdir -p "$O/dump" "$TMPDIR"
echo "start $(date '+%F %T')"
bash "$ROOT/runtime/csrc/build_ops.sh" "$INC" > "$O/build.log" 2>&1 || { echo "BUILD FAILED"; cat "$O/build.log"; exit 2; }
tail -2 "$O/build.log"
LIB=$ROOT/runtime/csrc/build/$(uname -m)/librvt_ops.so
declare -A F=([quiet]=$B/gen1_pi_benchmark_128.npy [busy]=$B/gen1_pi_busy_block_128.npy [typical]=$B/gen1_pi_typical_block_128.npy)
sha256sum "$LIB" "$ROOT/runtime/csrc/rvt_ops.cpp" "$M"/*.onnx ${F[quiet]} ${F[busy]} ${F[typical]} > "$O/files.sha256"
T="$PY $ROOT/pi/trial_rt.py"
m=dl_any_e03_esgg
for blk in quiet busy typical; do
  $T --model "$M/${m}_debug.onnx" --lib "$LIB" --label dump_${m}_$blk --out-dir "$O/dump" --frames ${F[$blk]} \
     --threads 4 --dump 128 > "$O/dump/log_${m}_$blk.txt" 2>&1 || echo "dump failed $m $blk"
done
$T --model "$M/${m}_debug.onnx" --lib "$LIB" --label dump1_${m}_busy --out-dir "$O/dump" --frames ${F[busy]} --threads 1 \
   --rvt-threads 1 --dump 128 > "$O/dump/log1_${m}_busy.txt" 2>&1 || echo "dump failed (1 thread) $m"
echo "end $(date '+%F %T')"
touch "$O/DONE"
