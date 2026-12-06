#!/usr/bin/env bash
# Collection v2 pipeline (PLAN_FEATURES.md) on one machine, after teacher.py has run.
# Run from the repository root:
#
#   bash research/bandit_router/vm2/run_v2.sh REFERENCES TEACHER_DIR OUT [TEST_PACKED]
#
# 1) collection v2 into OUT (resumable: finished problems are skipped), 2) replay check of 3 problems,
# 3) pack_v2 into OUT/packed, 4) train_v2 for each entry of TRAINS into OUT/train/NAME (finished
# penalties are reused), 5) if TEST_PACKED (a `pack_v2 --split none` held-out set) is given,
# evaluate_v2 of all trainings into OUT/evaluation/test.json.
# Settings (environment variables, defaults in brackets):
#   MODEL [models/TaH-plus-0.6B] CAP [4096] SEED [42] KEEP_RATE [0.125] VAL_KEEP_RATE [0.25]
#   BATCH [32] KV_POOL_GB [18]  DEVICE (training) [cuda] THREADS [8] PENALTIES ["0 0.05 0.2"]
#   TRAINS: v1 inputs (bandit and logistic objective), all inputs, decider warm starts, then the size
#           sweep all_teacher_w{64_d1,1024_d4,512_d8,256_d7_e4}_logistic (see the default below).
#           all_teacher = w256_d4; w256_d7_e4 is the checkpoint decider's backbone shape on all inputs;
#           NAME_logistic = NAME with --objective logistic (large routers collapse under the bandit
#           objective: v1 size sweep, 2026-12-03).
#   STAGES [all] (or collect: stop after the replay check; train: pack, train, evaluate)
set -euo pipefail
REFS=${1:?usage: run_v2.sh REFERENCES TEACHER_DIR OUT [TEST_PACKED]}; TEACHER=${2:?}; OUT=${3:?}; TEST=${4:-}
MODEL=${MODEL:-models/TaH-plus-0.6B}; CAP=${CAP:-4096}; SEED=${SEED:-42}
KEEP_RATE=${KEEP_RATE:-0.125}; VAL_KEEP_RATE=${VAL_KEEP_RATE:-0.25}; BATCH=${BATCH:-32}; KV_POOL_GB=${KV_POOL_GB:-18}
DEVICE=${DEVICE:-cuda}; THREADS=${THREADS:-8}; PENALTIES=${PENALTIES:-"0 0.05 0.2"}; STAGES=${STAGES:-all}
TRAINS=${TRAINS:-"v1_reference v1_teacher v1_teacher_logistic all_teacher_logistic
  decider_warm_teacher decider_warm_teacher_logistic decider_warm_reference
  all_teacher_w64_d1_logistic all_teacher_w1024_d4_logistic all_teacher_w512_d8_logistic
  all_teacher_w256_d7_e4_logistic all_teacher"}
PY=.venv-tah/bin/python
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/logs/run_v2.log"; }
[ -f pyproject.toml ] || { echo "run from the repository root"; exit 1; }
[ -f "$TEACHER/teacher.json" ] || { echo "no teacher pass in $TEACHER"; exit 1; }
mkdir -p "$OUT/logs"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}

if [ "$STAGES" != train ]; then
  note "collect v2 -> $OUT"
  "$PY" -u -m research.bandit_router.engine_run collect --references "$REFS" --output-dir "$OUT" --model "$MODEL" \
    --seed "$SEED" --max-reference-tokens "$CAP" --keep-mode uniform --keep-rate "$KEEP_RATE" \
    --validation-keep-rate "$VAL_KEEP_RATE" --batch-size "$BATCH" --cuda-graphs --kv-pool-gb "$KV_POOL_GB" \
    --teacher-dir "$TEACHER" >> "$OUT/logs/collect.log" 2>&1
  note "replay check"
  "$PY" -u -m research.bandit_router.engine_run verify --model "$MODEL" --run-dir "$OUT" --references "$REFS" \
    --teacher-dir "$TEACHER" --max-problems 3 >> "$OUT/logs/verify.log" 2>&1
  [ "$STAGES" = collect ] && { note "stopped after collection"; exit 0; }
fi

if [ ! -f "$OUT/packed/packed.json" ]; then
  note "pack"
  "$PY" -u -m research.bandit_router.pack_v2 --run-dir "$OUT" --references "$REFS" --output-dir "$OUT/packed" \
    >> "$OUT/logs/pack.log" 2>&1
fi

options() {
  # NAME_logistic: the same training with the non-saturating logistic objective (train_v2 --objective).
  if [[ $1 == *_logistic ]]; then
    local base; base=$(options "${1%_logistic}") || return 1
    echo "$base --objective logistic"; return 0
  fi
  case $1 in
    v1_reference) echo "--inputs v1 --reward reference" ;;
    v1_teacher) echo "--inputs v1 --reward teacher" ;;
    all_teacher) echo "--inputs all --reward teacher --width 256 --depth 4 --dropout 0.1" ;;
    decider_warm_reference) echo "--inputs decider --router decider --init decider --reward reference" ;;
    decider_warm_teacher) echo "--inputs decider --router decider --init decider --reward teacher" ;;
    all_teacher_w*_d*)  # size sweep: all_teacher_w{WIDTH}_d{DEPTH}[_e{EXPANSION}]
      [[ $1 =~ ^all_teacher_w([0-9]+)_d([0-9]+)(_e([0-9]+))?$ ]] || { echo "bad name $1" >&2; return 1; }
      local d=${BASH_REMATCH[2]} extra=""
      [ "$d" -gt 1 ] && extra="--dropout 0.1 --expansion ${BASH_REMATCH[4]:-1}"
      echo "--inputs all --reward teacher --width ${BASH_REMATCH[1]} --depth $d $extra" ;;
    *) echo "unknown training $1" >&2; return 1 ;;
  esac
}
DIRS=(); mkdir -p "$OUT/train"
for NAME in $TRAINS; do
  DIR="$OUT/train/$NAME"
  [ -f "$DIR/summary.json" ] && { note "skip $NAME (done)"; DIRS+=("$DIR"); continue; }
  OPTS=$(options "$NAME") || { note "unknown training $NAME"; continue; }
  note "train $NAME"
  # A failed training is logged and skipped; the others still run (unattended overnight runs).
  # shellcheck disable=SC2086
  "$PY" -u -m research.bandit_router.train_v2 --data "$OUT/packed" --output-dir "$DIR" --model "$MODEL" \
    --penalties $PENALTIES --device "$DEVICE" --threads "$THREADS" $OPTS > "$DIR.log" 2>&1 \
    || { note "train $NAME FAILED (see $DIR.log)"; continue; }
  DIRS+=("$DIR")
  "$PY" - "$DIR" <<'PY' | tee -a "$OUT/logs/run_v2.log"
import json, sys
s = json.load(open(sys.argv[1] + "/summary.json"))
v = s["matched_validation"]
print(f"{sys.argv[1]}: lambda {s['selected_penalty']:g}: nll {v['bandit']['token_nll']:.5f} "
      f"(imitation {v['imitation']['token_nll']:.5f}), teacher nll {v['bandit']['teacher_nll']:.5f}; "
      f"{s['seconds'] / 60:.0f} min")
PY
done

if [ -n "$TEST" ] && [ ! -f "$OUT/evaluation/test.json" ]; then
  note "evaluate on $TEST"
  mkdir -p "$OUT/evaluation"
  "$PY" -u -m research.bandit_router.evaluate_v2 --data "$TEST" --training-dirs "${DIRS[@]}" \
    --output "$OUT/evaluation/test.json" > "$OUT/logs/evaluate.log" 2>&1
fi
note "run_v2 finished"
