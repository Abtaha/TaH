#!/usr/bin/env bash
# Collection speed with 1, 2, 4, 6, 8 workers on this GPU (10 minutes each).
# Run from the repository root after setup.sh: bash research/bandit_router/vm2/speedtest.sh
set -uo pipefail
KIT=research/bandit_router/vm2
MODEL=${MODEL:-models/TaH-plus-0.6B}
COUNTS=${COUNTS:-"1 2 4 6 8"}
DURATION=${DURATION:-600}
BASE=$KIT/out/speedtest
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH CUDA_VISIBLE_DEVICES=0 MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}
rm -rf "$BASE"; mkdir -p "$BASE"
for W in $COUNTS; do
  D=$BASE/w$W; mkdir -p "$D"
  echo "== $W worker(s), $DURATION s"
  for k in $(seq 0 $((W - 1))); do
    OMP_NUM_THREADS=2 timeout "$DURATION" .venv-tah/bin/python -u -m research.bandit_router.engine_run collect \
      --references "$KIT/speedtest_references.jsonl" --output-dir "$D/run" --model "$MODEL" \
      --max-reference-tokens 1024 --feature-storage int8 --keep-mode uniform --keep-rate 0.5 \
      --validation-keep-rate 0.25 --shard "$k/$W" > "$D/worker$k.log" 2>&1 < /dev/null &
  done
  sleep 60
  for i in $(seq 1 $(( (DURATION - 90) / 10 ))); do
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits >> "$D/gpu.csv"; sleep 10
  done
  wait
  .venv-tah/bin/python "$KIT/speed_summary.py" "$D" "$W" | tee -a "$KIT/out/speedtest.jsonl"
done
echo "Send back: $KIT/out/speedtest.jsonl"
