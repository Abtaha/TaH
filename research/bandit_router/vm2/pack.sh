#!/usr/bin/env bash
# Package this machine's finished shards for transfer.
# Usage: bash research/bandit_router/vm2/pack.sh RUN_DIR TOTAL_WORKERS "IDS"
# Writes RUN_DIR/vm2_shards.tar and RUN_DIR/vm2_shards.sha256 (one line per shard).
set -euo pipefail
RUN=$1; TOTAL=$2; IDS=$3
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
.venv-tah/bin/python - "$RUN" "$TOTAL" "$IDS" <<'EOF'
import sys
from pathlib import Path
from research.bandit_router.engine_run import load_references, shard_path
run, total, ids = Path(sys.argv[1]), int(sys.argv[2]), {int(x) for x in sys.argv[3].split()}
records = load_references(run / "references.jsonl")
mine = [r for i, r in enumerate(records) if i % total in ids]
missing = [r["id"] for r in mine if not shard_path(run, r["id"]).exists()]
if missing:
    sys.exit(f"{len(missing)} of {len(mine)} problems are not finished yet, e.g. {missing[:3]}")
(run / "vm2_shard_list.txt").write_text("".join(f"shards/{shard_path(run, r['id']).name}\n" for r in mine))
print(f"{len(mine)} shards ready")
EOF
cd "$RUN"
sha256sum $(cat vm2_shard_list.txt) > vm2_shards.sha256
tar -cf vm2_shards.tar -T vm2_shard_list.txt vm2_shards.sha256 progress.shard*of${TOTAL}.json
ls -la vm2_shards.tar vm2_shards.sha256
echo "Upload vm2_shards.tar and vm2_shards.sha256."
