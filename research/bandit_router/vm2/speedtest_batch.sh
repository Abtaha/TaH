#!/usr/bin/env bash
# Batched collection speed: grid over batch size B and processes P (CUDA graphs on by default).
# Run from the repository root after setup.sh: bash research/bandit_router/vm2/speedtest_batch.sh
# Settings (environment variables, defaults in brackets):
#   CONFIGS   "B:P ..." pairs to run ["4:1 4:2 4:4 8:1 8:2 8:4 16:1 16:2 32:1"]
#   GRAPHS    1 = --cuda-graphs, 0 = eager [1]
#   DURATION  seconds per setting, including model load [240]
#   MAX_REF   --max-reference-tokens; the KV pool is sized for it [1024]
#   KV_POOL_GB  shared KV pool in GiB (--kv-pool-gb); empty: every lane sized for the cap []
#   REFS      references file; use solutions as long as the cap for realistic speed [speedtest_references.jsonl]
# Several processes share the GPU through NVIDIA MPS; the daemon is started if it is not running.
# Each result line in out/speedtest_batch.jsonl records B, P, graphs and the cap.
set -uo pipefail
KIT=research/bandit_router/vm2
MODEL=${MODEL:-models/TaH-plus-0.6B}
CONFIGS=${CONFIGS:-"4:1 4:2 4:4 8:1 8:2 8:4 16:1 16:2 32:1"}
GRAPHS=${GRAPHS:-1}
DURATION=${DURATION:-240}
MAX_REF=${MAX_REF:-1024}
REFS=${REFS:-$KIT/speedtest_references.jsonl}
KV_POOL_GB=${KV_POOL_GB:-}
POOL=""; [ -n "$KV_POOL_GB" ] && POOL="--kv-pool-gb $KV_POOL_GB"
BASE=$KIT/out/speedtest_batch
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH CUDA_VISIBLE_DEVICES=0 MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}
FLAG=""; [ "$GRAPHS" = 1 ] && FLAG="--cuda-graphs"
mkdir -p "$BASE"
for CONFIG in $CONFIGS; do
  B=${CONFIG%%:*}; P=${CONFIG##*:}
  if [ "$P" -gt 1 ] && ! pgrep -f "^nvidia-cuda-mps-control" > /dev/null; then
    nvidia-cuda-mps-control -d && echo "started the MPS daemon"
  fi
  D=$BASE/b${B}_p${P}_g${GRAPHS}_cap${MAX_REF}${KV_POOL_GB:+_pool$KV_POOL_GB}; rm -rf "$D"; mkdir -p "$D"
  echo "== B=$B, $P process(es), graphs=$GRAPHS, cap $MAX_REF, $DURATION s"
  for k in $(seq 0 $((P - 1))); do
    OMP_NUM_THREADS=2 timeout "$DURATION" .venv-tah/bin/python -u -m research.bandit_router.engine_run collect \
      --references "$REFS" --output-dir "$D/run" --model "$MODEL" \
      --max-reference-tokens "$MAX_REF" --feature-storage int8 --keep-mode uniform --keep-rate 0.5 \
      --validation-keep-rate 0.25 --shard "$k/$P" --batch-size "$B" $FLAG $POOL > "$D/worker$k.log" 2>&1 < /dev/null &
  done
  for i in $(seq 1 $(( (DURATION - 20) / 10 ))); do
    nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits >> "$D/gpu.csv"; sleep 10
  done
  wait
  .venv-tah/bin/python "$KIT/speed_summary_batch.py" "$D" "$B" "$P" "$GRAPHS" "$MAX_REF" "$REFS" "$KV_POOL_GB" | tee -a "$KIT/out/speedtest_batch.jsonl"
done
echo "Send back: $KIT/out/speedtest_batch.jsonl"
