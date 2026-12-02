#!/usr/bin/env bash
# Start (or resume) this machine's collection workers in the background.
# Usage, from the repository root:
#   bash research/bandit_router/vm2/collect.sh RUN_DIR TOTAL_WORKERS "IDS" [collection options...]
# Example:
#   bash research/bandit_router/vm2/collect.sh research/bandit_router/math10k_engine_X 8 "4 5 6 7" \
#     --max-reference-tokens 2048 --keep-mode uniform --keep-rate 0.5 --validation-keep-rate 0.25 --feature-storage int8
# Requires RUN_DIR/references.jsonl and RUN_DIR/collection.json received from the KAIST side.
# Running it again restarts only workers that are not running; finished problems are skipped.
set -euo pipefail
RUN=$1; TOTAL=$2; IDS=$3; shift 3
MODEL=${MODEL:-models/TaH-plus-0.6B}
[ -f "$RUN/references.jsonl" ] || { echo "missing $RUN/references.jsonl"; exit 1; }
[ -f "$RUN/collection.json" ] || { echo "missing $RUN/collection.json (copy the one from KAIST)"; exit 1; }
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}
mkdir -p "$RUN/logs"
for k in $IDS; do
  pidfile=$RUN/logs/worker$k.pid
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "worker $k/$TOTAL already running (pid $(cat "$pidfile"))"; continue
  fi
  OMP_NUM_THREADS=2 setsid nohup .venv-tah/bin/python -u -m research.bandit_router.engine_run collect \
    --references "$RUN/references.jsonl" --output-dir "$RUN" --model "$MODEL" --seed 42 --shard "$k/$TOTAL" "$@" \
    >> "$RUN/logs/worker$k.log" 2>&1 < /dev/null &
  echo $! > "$pidfile"
  echo "started worker $k/$TOTAL (pid $!)"
  sleep 20
done
sleep 60
for k in $IDS; do
  if ! kill -0 "$(cat "$RUN/logs/worker$k.pid")" 2>/dev/null; then
    echo "worker $k stopped early; last log lines:"; tail -20 "$RUN/logs/worker$k.log"; exit 1
  fi
done
echo "all workers running; check with status.sh"
