#!/bin/bash
# Latency and energy measurement on the Raspberry Pi 5, ONE part per call; the part ends by itself before its deadline.
#   bash pi/session.sh PART DEADLINE_S [--name NAME] [--idle] [--precheck S] [--configs LIST] [--rounds N]
#                      [--blocks LIST]
# PART        A_t4 (4 threads, 5 rounds), B_t1 (1 thread, 3 rounds) or P (one profiled run per model, block and
#             thread count 4 and 1, profile_runs.py);
# DEADLINE_S  deadline in seconds from the start of this script: a trial starts only if the elapsed time plus the
#             longest trial of the part so far stays within it;
# --idle      the idle-power minute (A_t4: before the trials, B_t1: after them), for the energy above idle;
# --precheck  length of the pre-check window before each trial in seconds (default 10; 0 = none). The check DURING
#             each trial (other processes below 1 % of the CPU, else the trial is repeated at the end of the round, at
#             most 3 attempts) is always on;
# --configs   names out of M0 M1 N1 (default all three), comma separated;
# --rounds    override the rounds of the part; --blocks: default quiet,busy,typical.
# Models (folder RVT_MODELS, default models/, made by scripts/export.sh): M0 = dense.onnx (dense RVT-T, plain ONNX
# Runtime), M1 = act_smlp_ffss_lffss_all.onnx (control: every token through the custom operators), N1 =
# dl_any_e03_esgg.onnx (the method). Blocks: RVT_BLOCKS (default blocks/, scripts/make_blocks.py). Operator library:
# RVT_LIB (default runtime/csrc/build/aarch64/librvt_ops.so, pi/prep.sh). Python with ONNX Runtime 1.32.0: RVT_PY
# (default python3).
# Output: runs/NAME/PART/ (trials_raw.csv, prechecks.csv, metadata.json, summary.csv, trials/) or runs/NAME/P/
# (profile_runs.csv, ONNX Runtime profiles, phase timers of the operators). Tables: python3 pi/make_tables.py runs/NAME
set -u
PART=${1:?PART}; DL=${2:?DEADLINE_S}; shift 2
NAME=session_$(date +%Y%m%d_%H%M%S); IDLE=0; PRE=10; CFG=M0,M1,N1; ROUNDS=; BLOCKS=quiet,busy,typical
while [ $# -gt 0 ]; do
  case $1 in
    --name) NAME=$2; shift 2;;
    --idle) IDLE=1; shift;;
    --precheck) PRE=$2; shift 2;;
    --configs) CFG=$2; shift 2;;
    --rounds) ROUNDS=$2; shift 2;;
    --blocks) BLOCKS=$2; shift 2;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
ROOT=$(cd "$(dirname "$0")/.." && pwd)
M=$(readlink -f "${RVT_MODELS:-$ROOT/models}")
export RVT_PI_DIR=$ROOT RVT_PY=${RVT_PY:-python3} RVT_LIB=$(readlink -f "${RVT_LIB:-$ROOT/runtime/csrc/build/aarch64/librvt_ops.so}")
export RVT_BLOCKS=$(readlink -f "${RVT_BLOCKS:-$ROOT/blocks}") TMPDIR=$ROOT/tmp PYTHONDONTWRITEBYTECODE=1
O=$ROOT/runs/$NAME
mkdir -p "$O" "$TMPDIR"
declare -A MOD=([M0]=$M/dense.onnx [M1]=$M/act_smlp_ffss_lffss_all.onnx:lib [N1]=$M/dl_any_e03_esgg.onnx:lib)
LIST=
for n in ${CFG//,/ }; do
  [ -n "${MOD[$n]:-}" ] || { echo "unknown configuration $n"; exit 2; }
  LIST="$LIST${LIST:+,}$n=${MOD[$n]}"
done
echo "start $(date '+%F %T') part $PART deadline ${DL} s name $NAME idle $IDLE precheck $PRE"
echo "configs: $LIST"
sha256sum "$RVT_LIB" "$M"/*.onnx "$ROOT"/pi/*.py "$ROOT"/pi/*.sh > "$O/files_$PART.sha256"
LEFT=$(( DL - SECONDS ))
S="$RVT_PY $ROOT/pi/session_rt.py"
case $PART in
  A_t4) I=none; [ $IDLE = 1 ] && I=before
        $S "$O" --part A_t4 --threads 4 --rounds ${ROUNDS:-5} --configs "$LIST" --blocks $BLOCKS --idle $I \
           --precheck $PRE --deadline-s $LEFT;;
  B_t1) I=none; [ $IDLE = 1 ] && I=after
        $S "$O" --part B_t1 --threads 1 --rounds ${ROUNDS:-3} --configs "$LIST" --blocks $BLOCKS --idle $I \
           --precheck $PRE --deadline-s $LEFT;;
  P)    $RVT_PY "$ROOT/pi/profile_runs.py" "$O/P" --configs "$LIST" --blocks $BLOCKS --threads 4,1 --precheck $PRE \
           --deadline-s $LEFT;;
  *) echo "unknown part $PART"; exit 2;;
esac
rc=$?
echo "end $(date '+%F %T') rc $rc after $SECONDS s"
touch "$O/DONE_$PART"
exit $rc
