#!/usr/bin/env bash
# No arguments list named steps; STEP [NAME] [SEED] --dry-run prints commands without running them.
set -euo pipefail
chapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$chapter_dir/scripts/reproduce.py" "$@"
