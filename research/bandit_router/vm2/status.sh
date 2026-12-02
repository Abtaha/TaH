#!/usr/bin/env bash
# Progress of this machine's workers. Usage: bash research/bandit_router/vm2/status.sh RUN_DIR TOTAL_WORKERS "IDS"
set -uo pipefail
RUN=$1; TOTAL=$2; IDS=$3
date -u +"%F %T UTC"
for k in $IDS; do
  state=stopped
  [ -f "$RUN/logs/worker$k.pid" ] && kill -0 "$(cat "$RUN/logs/worker$k.pid")" 2>/dev/null && state=running
  progress=$RUN/progress.shard${k}of${TOTAL}.json
  if [ -f "$progress" ]; then
    python3 - "$progress" "$k" "$state" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
line = f"worker {sys.argv[2]}: {sys.argv[3]:8s} {p['completed_problems']}/{p['total_problems']} problems, {p['tokens_per_second']:.1f} tok/s"
if 'batch_size' in p:  # batched collection
    line += f", batch {p['batch_size']}, step {p.get('step_path', '?')}"
    if p.get('lane_occupancy') is not None:
        line += f", lanes busy {100 * p['lane_occupancy']:.0f}%"
print(line)
PY
  else
    echo "worker $k: $state (no finished problem yet)"
  fi
  grep -qE "shard_complete|cache_complete" "$RUN/logs/worker$k.log" 2>/dev/null && echo "worker $k: FINISHED"
  grep -m1 -E "Error|Traceback" "$RUN/logs/worker$k.log" 2>/dev/null && echo "worker $k: see $RUN/logs/worker$k.log"
done
echo "shards on disk: $(ls "$RUN/shards" 2>/dev/null | grep -c '\.pt$')"
df -h "$RUN" | tail -1
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
