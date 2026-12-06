#!/usr/bin/env bash
# Router size sweep on an existing cache.pt (CPU only): router shapes, each with the given penalties.
# Run from the repository root:  bash research/bandit_router/vm2/router_sweep.sh RUN_DIR
# Writes RUN_DIR/sweep/w{W}_d{D}[_e{E}]/ (train_sweep output; finished penalties are skipped on rerun)
# and appends one line per finished configuration to RUN_DIR/sweep/log.txt.
# Settings (environment variables, defaults in brackets):
#   CONFIGS: width:depth:expansion, cheapest first ["128:1:1 128:2:1 128:4:1 128:8:1 512:1:1 512:2:1
#            512:4:1 512:8:1 256:7:4"]; 256:7:4 is the checkpoint decider's backbone shape (6 blocks of
#            256 -> 1024 -> 256) on the bandit's inputs.
#   PENALTIES ["0 0.2"]  DROPOUT for depth > 1 [0.1]  THREADS [8]  EPOCHS [60]  PATIENCE [10]
# One training process at a time: each loads cache.pt into RAM.
set -euo pipefail
RUN=${1:?usage: router_sweep.sh RUN_DIR}
CONFIGS=${CONFIGS:-"128:1:1 128:2:1 128:4:1 128:8:1 512:1:1 512:2:1 512:4:1 512:8:1 256:7:4"}
PENALTIES=${PENALTIES:-"0 0.2"}
DROPOUT=${DROPOUT:-0.1}; THREADS=${THREADS:-8}; EPOCHS=${EPOCHS:-60}; PATIENCE=${PATIENCE:-10}
[ -f "$RUN/cache.pt" ] || { echo "no $RUN/cache.pt"; exit 1; }
mkdir -p "$RUN/sweep"
for CONFIG in $CONFIGS; do
  IFS=: read -r W D E <<< "$CONFIG"
  OUT="$RUN/sweep/w${W}_d${D}"; [ "$E" -gt 1 ] && OUT="${OUT}_e${E}"
  [ -f "$OUT/summary.json" ] && { echo "skip $OUT (done)"; continue; }
  EXTRA=(); [ "$D" -gt 1 ] && EXTRA=(--dropout "$DROPOUT" --expansion "$E")
  echo "$(date -u +%FT%TZ) start width $W depth $D expansion $E" | tee -a "$RUN/sweep/log.txt"
  .venv-tah/bin/python -u -m research.bandit_router.train_sweep --cache "$RUN/cache.pt" --output-dir "$OUT" \
    --low-memory --threads "$THREADS" --penalties $PENALTIES --epochs "$EPOCHS" --patience "$PATIENCE" \
    --width "$W" --depth "$D" "${EXTRA[@]}" > "$OUT.log" 2>&1
  .venv-tah/bin/python - "$OUT" <<'PY' | tee -a "$RUN/sweep/log.txt"
import json, sys
s = json.load(open(sys.argv[1] + "/summary.json"))
parts = [f"lambda {r['penalty']:g}: nll {r['validation']['bandit']['token_nll']:.5f} (epoch {r['best_epoch']}/{r['epochs_run']})"
         for r in s["sweep"]]
print(f"{sys.argv[1]}: imitation {s['matched_validation']['imitation']['token_nll']:.5f}; " + "; ".join(parts)
      + f"; {s['seconds'] / 60:.0f} min")
PY
done
echo "$(date -u +%FT%TZ) sweep finished" | tee -a "$RUN/sweep/log.txt"
