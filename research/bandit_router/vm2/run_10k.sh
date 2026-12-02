#!/usr/bin/env bash
# Single-machine 10K pipeline (VM2): 1) problem list, 2) batched collection + merge into cache.pt,
# 3) history replay check, training sweep, audit and generation checks (experiment.py).
# Run from the repository root.
#
#   bash research/bandit_router/vm2/run_10k.sh start  RUN_DIR [--shards-dir DIR]   start in the background
#   bash research/bandit_router/vm2/run_10k.sh status RUN_DIR                      progress, ETA, disk
#   bash research/bandit_router/vm2/run_10k.sh run    RUN_DIR [--shards-dir DIR]   same as start, in the foreground
#   bash research/bandit_router/vm2/run_10k.sh check  RUN_DIR [--shards-dir DIR]   only the disk/RAM/GPU checks
#
# RUN_DIR may be anywhere (also on another disk). --shards-dir DIR keeps the per-problem shards on
# another disk: RUN_DIR/shards becomes a link to DIR; everything else (cache.pt, training, logs) stays
# in RUN_DIR. Give the same --shards-dir every time (or none after the link exists).
# Running the same command again resumes: the problem list is reused, finished problems are skipped,
# and finished training stages and penalties are reused.
#
# Settings (environment variables; defaults = PLAN_10K.md main path). Keep them identical across
# restarts of one run: collection.json and experiment.json refuse changes.
#   COUNT=10000 CAP=4096 SEED=42 MODEL=models/TaH-plus-0.6B
#   KEEP_MODE=uniform KEEP_RATE=0.125 VAL_KEEP_RATE=0.25   (KEEP_MODE=all: every token)
#   FEATURE_STORAGE=float16 (or int8)  BATCH=32 KV_POOL_GB=20  TRAIN_THREADS=8 GEN_TOKENS=4096
#   STAGES=all (or collect: stop after cache.pt; train: only the steps after collection)
#   FORCE=1: start although the space check fails or another process uses the GPU
set -euo pipefail
COMMAND=${1:-}; RUN=${2:-}
[ $# -ge 2 ] && shift 2 || { sed -n '2,25p' "$0"; exit 2; }
SHARDS_DIR=""
while [ $# -gt 0 ]; do
  case $1 in
    --shards-dir) SHARDS_DIR=$2; shift 2 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
done
COUNT=${COUNT:-10000}; CAP=${CAP:-4096}; SEED=${SEED:-42}; MODEL=${MODEL:-models/TaH-plus-0.6B}
KEEP_MODE=${KEEP_MODE:-uniform}; KEEP_RATE=${KEEP_RATE:-0.125}; VAL_KEEP_RATE=${VAL_KEEP_RATE:-0.25}
FEATURE_STORAGE=${FEATURE_STORAGE:-float16}; BATCH=${BATCH:-32}; KV_POOL_GB=${KV_POOL_GB:-20}
TRAIN_THREADS=${TRAIN_THREADS:-8}; GEN_TOKENS=${GEN_TOKENS:-4096}; STAGES=${STAGES:-all}; FORCE=${FORCE:-0}
PY=.venv-tah/bin/python
fail() { echo "PIPELINE STOPPED: $*"; exit 1; }
note() { echo "$(date -u +%FT%TZ) $*"; }

[ -f pyproject.toml ] && [ -d research/bandit_router ] || fail "run this from the repository root"
[ -x "$PY" ] || fail "missing $PY: run research/bandit_router/vm2/setup.sh first"
[ -f "$MODEL/model.safetensors" ] || fail "checkpoint not found at $MODEL"
case $STAGES in all|collect|train) ;; *) fail "STAGES must be all, collect or train" ;; esac
case $KEEP_MODE in all|uniform) ;; *) fail "KEEP_MODE must be all or uniform" ;; esac
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} MAX_JOBS=${MAX_JOBS:-2}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}

# One option list for experiment.py (problem list + steps after collection) and one for the collector;
# they produce the same collection settings as experiment.py's own collection step would.
SAMPLING=()
[ "$KEEP_MODE" = uniform ] && SAMPLING=(--keep-mode uniform --keep-rate "$KEEP_RATE" --validation-keep-rate "$VAL_KEEP_RATE")
STORAGE=()
[ "$FEATURE_STORAGE" != float16 ] && STORAGE=(--feature-storage "$FEATURE_STORAGE")
BATCHING=(--batch-size "$BATCH" --cuda-graphs --kv-pool-gb "$KV_POOL_GB")
EXPERIMENT=(--backend engine --output-dir "$RUN" --model "$MODEL" --seed "$SEED" --count "$COUNT"
            --max-reference-tokens "$CAP" "${SAMPLING[@]}" "${STORAGE[@]}" --low-memory-training
            "${BATCHING[@]}" --train-threads "$TRAIN_THREADS" --generation-max-tokens "$GEN_TOKENS")
COLLECT=(--references "$RUN/references.jsonl" --output-dir "$RUN" --model "$MODEL" --seed "$SEED"
         --max-reference-tokens "$CAP" "${SAMPLING[@]}" "${STORAGE[@]}" "${BATCHING[@]}")

link_shards() {
  [ -n "$SHARDS_DIR" ] || return 0
  mkdir -p "$SHARDS_DIR" "$RUN"
  local target; target=$(cd "$SHARDS_DIR" && pwd -P)
  if [ -L "$RUN/shards" ]; then
    [ "$(readlink -f "$RUN/shards")" = "$target" ] || fail "$RUN/shards already links to $(readlink -f "$RUN/shards"), not $target"
  elif [ -d "$RUN/shards" ]; then
    [ -z "$(ls -A "$RUN/shards")" ] || fail "$RUN/shards already holds shards; move them into $target first, or omit --shards-dir"
    rmdir "$RUN/shards"
  fi
  [ -L "$RUN/shards" ] || { ln -s "$target" "$RUN/shards"; note "shards: $RUN/shards -> $target"; }
}

check() {
  # Space still needed: shards (unless collection is done) and cache.pt, with 10% margin.
  "$PY" - "$RUN" "$COUNT" "$CAP" "$KEEP_MODE" "$KEEP_RATE" "$VAL_KEEP_RATE" "$FEATURE_STORAGE" <<'EOF' || return 1
import json, os, shutil, sys
from pathlib import Path
run, count, cap, mode, keep, val_keep, storage = sys.argv[1:]
run, count = Path(run), int(count)
refs = run / "references.jsonl"
tokens = (sum(json.loads(l).get("reference_tokens", 0) for l in refs.open()) if refs.exists()
          else count * {1024: 801, 2048: 1525, 4096: 2561}.get(int(cap), int(cap) * 0.62))
keep, val_keep = (1.0, 1.0) if mode == "all" else (float(keep), float(val_keep))
train_bytes = 3108 if storage == "int8" else 6156
rows_train, rows_val = 0.9 * tokens * keep, 0.1 * tokens * val_keep
data = (rows_train * train_bytes + rows_val * 6156 + tokens * 8) * 1.10 / 1e9
shards_dir = run / "shards"
shards_done = (run / "cache.pt").exists()
need = {}
def add(path, gb):
    path = Path(path)
    while not path.exists():
        path = path.parent
    dev = os.stat(path).st_dev
    need.setdefault(dev, [str(path), 0.0])[1] += gb
if not shards_done:
    add(shards_dir.resolve() if shards_dir.exists() else run, data)
if not (run / "cache.pt").exists():
    add(run, data)
ok = True
print(f"estimate: {tokens / 1e6:.1f}M reference tokens, ~{data:.0f} GB of shards and ~{data:.0f} GB for cache.pt")
for dev, (path, gb) in need.items():
    free = shutil.disk_usage(path).free / 1e9
    print(f"disk {path}: needs ~{gb:.0f} GB, free {free:.0f} GB" + ("" if free >= gb else "  <-- NOT ENOUGH"))
    ok &= free >= gb
ram = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 1e6
print(f"RAM {ram:.0f} GB; training loads cache.pt (~{data / 1.1:.0f} GB) with --low-memory"
      + ("" if ram >= data / 1.1 + 4 else "  <-- probably NOT ENOUGH (use fewer tokens or int8)"))
sys.exit(0 if ok else 1)
EOF
}

# Other GPU jobs (the NVIDIA MPS server itself is not a job).
gpu_busy() { [ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -e '^$' -e 'nvidia-cuda-mps-server' || true)" ]; }

run_pipeline() {
  mkdir -p "$RUN/logs"
  note "pipeline start: STAGES=$STAGES COUNT=$COUNT CAP=$CAP KEEP_MODE=$KEEP_MODE KEEP_RATE=$KEEP_RATE VAL_KEEP_RATE=$VAL_KEEP_RATE FEATURE_STORAGE=$FEATURE_STORAGE BATCH=$BATCH KV_POOL_GB=$KV_POOL_GB"
  link_shards
  if [ ! -f "$RUN/references.jsonl" ] || [ ! -f "$RUN/experiment.json" ]; then
    note "step 1/3: problem list (prepare_math; reused if $RUN/references.jsonl exists)"
    "$PY" -u -m research.bandit_router.experiment "${EXPERIMENT[@]}" --prepare-only
  fi
  if ! check; then
    [ "$FORCE" = 1 ] && note "space check failed; continuing because FORCE=1" || fail "not enough disk space (see above); use --shards-dir, another RUN_DIR, or FORCE=1"
  fi
  if [ "$STAGES" != train ] && [ ! -f "$RUN/cache.pt" ]; then
    if gpu_busy; then
      [ "$FORCE" = 1 ] && note "another process uses the GPU; continuing because FORCE=1" || fail "another process uses the GPU (nvidia-smi); stop it or set FORCE=1"
    fi
    note "step 2/3: batched collection (resumes; merges into cache.pt at the end)"
    OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} "$PY" -u -m research.bandit_router.engine_run collect "${COLLECT[@]}"
    [ -f "$RUN/cache.pt" ] || fail "collection ended without cache.pt; see the log above"
  fi
  [ "$STAGES" = collect ] && { note "collection done: $RUN/cache.pt"; return 0; }
  [ -f "$RUN/cache.pt" ] || fail "no $RUN/cache.pt: run the collection first (STAGES=all or collect)"
  note "step 3/3: history replay, training sweep, audit, generation checks (experiment.py)"
  "$PY" -u -m research.bandit_router.experiment "${EXPERIMENT[@]}"
  note "pipeline done: $RUN/training/summary.json"
}

status() {
  local pidfile=$RUN/logs/pipeline.pid
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then echo "pipeline: running (pid $(cat "$pidfile"))"; else echo "pipeline: not running"; fi
  [ -f "$RUN/logs/pipeline.log" ] && { echo "--- last pipeline log lines"; grep -E '^[0-9]{4}-|PIPELINE|Traceback|Error' "$RUN/logs/pipeline.log" | tail -6; }
  "$PY" - "$RUN" <<'EOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
refs = run / "references.jsonl"
total = sum(json.loads(l).get("reference_tokens", 0) for l in refs.open()) if refs.exists() else None
p = run / "progress.json"
if p.exists():
    q = json.loads(p.read_text())
    line = (f"collection: {q['completed_problems']}/{q['total_problems']} problems, "
            f"{q['tokens_per_second']:.0f} tok/s finished-problem rate")
    rate = q.get("computed_tokens_per_second")
    if rate:
        line += f", {rate:.0f} tok/s computed, lanes busy {100 * q.get('lane_occupancy', 0):.0f}%"
        if total:
            left = max(0, total - q.get("tokens_computed", 0))
            line += f", ~{left / rate / 3600:.1f} h left"
    print(line)
elif refs.exists():
    print("collection: not started (or no problem finished yet)")
if (run / "cache.pt").exists():
    print("cache.pt: present")
s = run / "status.json"
if s.exists():
    print("experiment.py stage:", json.loads(s.read_text()).get("stage"))
if (run / "training" / "summary.json").exists():
    t = json.loads((run / "training" / "summary.json").read_text())
    print(f"training: selected lambda {t['selected_penalty']}, epoch {t['selected_epoch']}")
EOF
  df -h "$RUN" | tail -1
  [ -L "$RUN/shards" ] && df -h "$(readlink -f "$RUN/shards")" | tail -1 || true
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
}

case $COMMAND in
  run) run_pipeline ;;
  check) link_shards; check ;;
  status) status ;;
  start)
    mkdir -p "$RUN/logs"
    pidfile=$RUN/logs/pipeline.pid
    if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then fail "already running (pid $(cat "$pidfile"))"; fi
    args=(run "$RUN"); [ -n "$SHARDS_DIR" ] && args+=(--shards-dir "$SHARDS_DIR")
    setsid nohup bash "$0" "${args[@]}" >> "$RUN/logs/pipeline.log" 2>&1 < /dev/null &
    echo $! > "$pidfile"
    sleep 5
    kill -0 "$(cat "$pidfile")" 2>/dev/null || { tail -20 "$RUN/logs/pipeline.log"; fail "pipeline stopped right away"; }
    echo "pipeline started (pid $(cat "$pidfile")); log: $RUN/logs/pipeline.log"
    echo "progress: bash $0 status $RUN" ;;
  *) sed -n '2,25p' "$0"; exit 2 ;;
esac
