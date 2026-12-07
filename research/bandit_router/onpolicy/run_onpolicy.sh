#!/usr/bin/env bash
# One round of on-policy distillation of the router (README.md here). Run from the repository root:
#
#   bash research/bandit_router/onpolicy/run_onpolicy.sh OUT
#
# 1) generate_onpolicy: the router (MODEL at CONFIG's threshold) answers PROBLEMS train-split MoT
#    questions -> OUT/references.jsonl; 2) teacher.py (TaH+ 1.7B top-20) on those answers;
# 3) engine_run collect with the router's own decisions as the history; 4) pack_v2;
# 5) train_v2, warm-started from the router (decider-shaped, teacher reward, logistic objective), checkpoint
#    selected by teacher NLL: the reference text is the starting router's own sample, so reference NLL
#    penalises any change and always picks the starting weights (round 1, 2026-12-07);
# 6) export_decider (held-out = the off-policy test pack); 7) calibrate_generation to the decider's
# two-pass share in free generation. Every stage is skipped when its output exists (resumable).
# Settings (environment variables, defaults in brackets):
#   REFS [math10k_engine_20261202/references.jsonl]  MODEL [models/TaH-plus-0.6B-bandit-v2]
#   CONFIG [eval/paper085/eval_tah_bandit_v2_085.yaml]  PROBLEMS [4000]  CAP [4096]  SEED [42]
#   GEN_BATCH [64]  BATCH [32]  KV_POOL_GB [18]  PENALTIES ["0.2"]  HELD_OUT [math10k_test_v2 packed]
#   EXPORT [models/TaH-plus-0.6B-bandit-onpolicy-r1]  STAGES [all] (or data: stop after collection)
set -euo pipefail
OUT=${1:?usage: run_onpolicy.sh OUT}
DATA=/mnt/windows/TaH-data
REFS=${REFS:-$DATA/math10k_engine_20261202/references.jsonl}
MODEL=${MODEL:-models/TaH-plus-0.6B-bandit-v2}
CONFIG=${CONFIG:-research/bandit_router/eval/paper085/eval_tah_bandit_v2_085.yaml}
PROBLEMS=${PROBLEMS:-4000}; CAP=${CAP:-4096}; SEED=${SEED:-42}; GEN_BATCH=${GEN_BATCH:-64}
BATCH=${BATCH:-32}; KV_POOL_GB=${KV_POOL_GB:-18}; PENALTIES=${PENALTIES:-0.2}; STAGES=${STAGES:-all}
HELD_OUT=${HELD_OUT:-$DATA/math10k_test_v2_20261203/packed}
EXPORT=${EXPORT:-models/TaH-plus-0.6B-bandit-onpolicy-r1}
PY=.venv-tah/bin/python
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/logs/run_onpolicy.log"; }
[ -f pyproject.toml ] || { echo "run from the repository root"; exit 1; }
mkdir -p "$OUT/logs"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}
# The router's evaluation threshold (bf16 value from CONFIG) drives generation and the collection history.
THRESHOLD=$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['iter_decider_kwargs']['threshold'])" "$CONFIG")
note "on-policy round: model $MODEL threshold $THRESHOLD problems $PROBLEMS -> $OUT"

if [ ! -f "$OUT/generation.done" ]; then
  note "generate"
  "$PY" -u -m research.bandit_router.generate_onpolicy --references "$REFS" --model "$MODEL" --config "$CONFIG" \
    --output "$OUT/references.jsonl" --problems "$PROBLEMS" --max-new-tokens "$CAP" --batch-size "$GEN_BATCH" \
    --seed "$SEED" >> "$OUT/logs/generate.log" 2>&1
  touch "$OUT/generation.done"
fi
if [ ! -f "$OUT/teacher/teacher.json" ]; then
  note "teacher"
  "$PY" -u -m research.bandit_router.teacher --references "$OUT/references.jsonl" --output-dir "$OUT/teacher" \
    --max-reference-tokens "$CAP" >> "$OUT/logs/teacher.log" 2>&1
fi
if [ ! -f "$OUT/collection.done" ]; then
  note "collect (history: $MODEL at $THRESHOLD)"
  "$PY" -u -m research.bandit_router.engine_run collect --references "$OUT/references.jsonl" --output-dir "$OUT" \
    --model "$MODEL" --imitation-threshold "$THRESHOLD" --seed "$SEED" --max-reference-tokens "$CAP" \
    --keep-mode uniform --keep-rate 0.125 --validation-keep-rate 0.25 --batch-size "$BATCH" --cuda-graphs \
    --kv-pool-gb "$KV_POOL_GB" --teacher-dir "$OUT/teacher" >> "$OUT/logs/collect.log" 2>&1
  "$PY" -u -m research.bandit_router.engine_run verify --model "$MODEL" --imitation-threshold "$THRESHOLD" \
    --run-dir "$OUT" --references "$OUT/references.jsonl" --teacher-dir "$OUT/teacher" --max-problems 3 \
    >> "$OUT/logs/verify.log" 2>&1
  touch "$OUT/collection.done"
fi
[ "$STAGES" = data ] && { note "stopped after collection"; exit 0; }
if [ ! -f "$OUT/packed/packed.json" ]; then
  note "pack"
  "$PY" -u -m research.bandit_router.pack_v2 --run-dir "$OUT" --references "$OUT/references.jsonl" \
    --output-dir "$OUT/packed" >> "$OUT/logs/pack.log" 2>&1
fi
TRAIN=$OUT/train/warm_router_teacher_logistic
if [ ! -f "$TRAIN/summary.json" ]; then
  note "train (warm start from $MODEL)"
  mkdir -p "$OUT/train"
  # shellcheck disable=SC2086
  "$PY" -u -m research.bandit_router.train_v2 --data "$OUT/packed" --output-dir "$TRAIN" --model "$MODEL" \
    --inputs decider --router decider --init decider --reward teacher --objective logistic --select teacher \
    --penalties $PENALTIES --device cuda --threads 8 > "$TRAIN.log" 2>&1
fi
CKPT=$TRAIN/selected_router.pt
if [ ! -f "$EXPORT/export.json" ]; then
  note "export $CKPT -> $EXPORT"
  "$PY" -u -m research.bandit_router.export_decider --router "$CKPT" --data "$OUT/packed" --held-out "$HELD_OUT" \
    --output-dir "$EXPORT" >> "$OUT/logs/export.log" 2>&1
fi
if [ ! -f "$OUT/calibration.json" ]; then
  note "calibrate generation"
  "$PY" -u -m research.bandit_router.calibrate_generation --references "$REFS" --router-model "$EXPORT" \
    --router-config "$CONFIG" --base-config research/bandit_router/eval/paper085/eval_tah_085.yaml --low 0.2 \
    --output "$OUT/calibration.json" >> "$OUT/logs/calibrate.log" 2>&1
fi
note "on-policy round finished; threshold $("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['chosen_threshold'])" "$OUT/calibration.json")"
