#!/usr/bin/env bash
# Benchmarks of an exported router checkpoint committed under onpolicy/checkpoints/NAME, on any machine
# set up with vm2/setup.sh (base checkpoint models/TaH-plus-0.6B present). Run from the repository root:
#
#   bash research/bandit_router/onpolicy/eval_vm2.sh NAME OUT [SEEDS] [BENCHMARKS]
#
# 1) builds models/NAME: the committed router files (iter_decider.bin, tah_config.json, export.json, and lora/
#    if committed; checked against sha256.txt) plus links to every other file of models/TaH-plus-0.6B, as
#    export_decider.py lays it out; 2) runs research/bandit_router/eval/NAME/protocols/BENCH.yaml for every
#    seed and benchmark (run_protocol.py run + merge, resumable: finished runs are skipped, failed runs are
#    retried); 3) packs the merged outputs into OUT/results_NAME.tgz.
# Defaults: SEEDS "42 1234 2024", BENCHMARKS "gsm8k math500".
# Send back: OUT/results_NAME.tgz and OUT/chain.log.
set -uo pipefail
NAME=${1:?usage: eval_vm2.sh NAME OUT [SEEDS] [BENCHMARKS]}; OUT=${2:?}
SEEDS=${3:-"42 1234 2024"}; BENCHMARKS=${4:-"gsm8k math500"}
SRC=research/bandit_router/onpolicy/checkpoints/$NAME
PROTOCOLS=research/bandit_router/eval/$NAME/protocols
BASE=models/TaH-plus-0.6B; MODEL=models/$NAME
PY=.venv-tah/bin/python
[ -f pyproject.toml ] || { echo "run from the repository root"; exit 1; }
[ -d "$SRC" ] && [ -d "$PROTOCOLS" ] || { echo "no $SRC or $PROTOCOLS (git pull?)"; exit 1; }
[ -f "$BASE/model.safetensors" ] || { echo "no base checkpoint $BASE (run vm2/setup.sh)"; exit 1; }
(cd "$SRC" && sha256sum -c sha256.txt) || { echo "router files do not match sha256.txt"; exit 1; }
mkdir -p "$MODEL" "$OUT"
for f in "$BASE"/* "$BASE"/.cache; do
  [ -e "$f" ] || continue
  b=$(basename "$f")
  case $b in iter_decider.bin|tah_config.json|export.json) continue ;; esac
  [ "$b" = lora ] && [ -d "$SRC/lora" ] && continue  # the checkpoint's own second-pass adapter
  [ -e "$MODEL/$b" ] || ln -s "$(realpath "$f")" "$MODEL/$b"
done
cp "$SRC"/iter_decider.bin "$SRC"/tah_config.json "$SRC"/export.json "$MODEL/"
if [ -d "$SRC/lora" ]; then mkdir -p "$MODEL/lora"; cp "$SRC"/lora/* "$MODEL/lora/"; fi
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}
LOG=$OUT/chain.log
note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
note "commit $(git rev-parse HEAD) model $MODEL seeds $SEEDS benchmarks $BENCHMARKS"
for SEED in $SEEDS; do
  for BENCH in $BENCHMARKS; do
    RUN=$OUT/${NAME}_${BENCH}_seed$SEED
    [ -f "$RUN/canonical/merge_provenance.json" ] && { note "skip $RUN (done)"; continue; }
    note "start $RUN"; ok=0
    for attempt in 1 2 3; do
      if "$PY" script/tah/evaluation/run_protocol.py run --config "$PROTOCOLS/$BENCH.yaml" --model_path "$MODEL" \
           --backend tah_engine --seed "$SEED" --output_root "$RUN" --logger_level WARNING >> "$RUN.log" 2>&1 \
         && "$PY" script/tah/evaluation/run_protocol.py merge --output_root "$RUN" >> "$RUN.log" 2>&1; then ok=1; break; fi
      note "$RUN attempt $attempt failed"; sleep 120
    done
    [ $ok = 1 ] && note "done $RUN" || note "FAILED $RUN (see $RUN.log)"
  done
done
tar -czf "$OUT/results_$NAME.tgz" -C "$OUT" chain.log $(cd "$OUT" && ls -d ${NAME}_*_seed* 2>/dev/null | grep -v '\.log$')
note "packed $OUT/results_$NAME.tgz"
