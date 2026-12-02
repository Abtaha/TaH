#!/usr/bin/env bash
# Start (or resume) this machine's collection workers in the background.
# Usage, from the repository root:
#   bash research/bandit_router/vm2/collect.sh RUN_DIR TOTAL_WORKERS "IDS" [collection options...]
# Single machine, one batched process (the main path; it merges into RUN_DIR/cache.pt when done):
#   bash research/bandit_router/vm2/collect.sh research/bandit_router/math10k_engine_X 1 "0" \
#     --max-reference-tokens 4096 --keep-mode uniform --keep-rate 0.125 --validation-keep-rate 0.25 \
#     --batch-size 32 --cuda-graphs --kv-pool-gb 20
# Requires RUN_DIR/references.jsonl. When other machines own some of the workers (IDS is not all of
# 0..TOTAL_WORKERS-1), RUN_DIR/collection.json from the first machine is required too, so that any
# difference in code, versions, checkpoint or options stops the workers.
# Running it again restarts only workers that are not running; finished problems are skipped.
set -euo pipefail
RUN=$1; TOTAL=$2; IDS=$3; shift 3
MODEL=${MODEL:-models/TaH-plus-0.6B}
[ -f "$RUN/references.jsonl" ] || { echo "missing $RUN/references.jsonl"; exit 1; }
if [ "$(wc -w <<< "$IDS")" -lt "$TOTAL" ] && [ ! -f "$RUN/collection.json" ]; then
  echo "missing $RUN/collection.json (other machines own some workers: copy theirs)"; exit 1
fi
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
