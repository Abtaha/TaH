#!/usr/bin/env bash
# VM2 setup and self-check. Run from the repository root: bash research/bandit_router/vm2/setup.sh
set -euo pipefail
KIT=research/bandit_router/vm2
MODEL=${MODEL:-models/TaH-plus-0.6B}
REVISION=4146573047b263eb7f922f539fed4d5f471ab766
OUT=$KIT/out
mkdir -p "$OUT"
exec > >(tee "$OUT/setup.log") 2>&1
step() { echo; echo "==== $*"; }
fail() { echo "SETUP FAILED: $*"; exit 1; }

[ -f pyproject.toml ] && [ -d research/bandit_router ] || fail "run this from the repository root"

step "1/6 system checks"
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv | tee "$OUT/gpu.txt"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
command -v nvcc >/dev/null || fail "nvcc not found: install CUDA Toolkit 12.x or set CUDA_HOME"
nvcc --version | tail -2
nvcc --version | grep -q "release 12\." || fail "CUDA Toolkit major version must be 12 (torch is cu124)"
command -v python3.10 >/dev/null || fail "python3.10 not found"
python3.10 -c "import sysconfig, os, sys; p = sysconfig.get_paths()['include'] + '/Python.h'; sys.exit(0 if os.path.exists(p) else 1)" \
  || fail "Python 3.10 headers missing: install python3.10-dev (Debian/Ubuntu) or python3.10-devel (Fedora)"
command -v git >/dev/null || fail "git not found"
df -h . | tail -1; free -g | head -2; nproc
git log -1 --format='commit %H' | tee "$OUT/commit.txt"

CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$CC}
export MAX_JOBS=${MAX_JOBS:-2}
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

step "2/6 Python environment (.venv-tah, pinned to the KAIST versions)"
[ -x .venv-tah/bin/python ] || python3.10 -m venv .venv-tah
.venv-tah/bin/python -m pip install --quiet --upgrade pip
.venv-tah/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r "$KIT/requirements-lock.txt"
.venv-tah/bin/python -m pip install --quiet --no-deps -e .
.venv-tah/bin/python - <<'EOF'
import torch, flashinfer, triton, transformers, tokenizers
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("flashinfer", flashinfer.__version__, "triton", triton.__version__,
      "transformers", transformers.__version__, "tokenizers", tokenizers.__version__)
assert torch.__version__ == "2.6.0+cu124", "torch must be 2.6.0+cu124 (same as KAIST)"
assert flashinfer.__version__ == "0.2.5" and triton.__version__ == "3.2.0"
assert torch.cuda.is_available()
EOF
.venv-tah/bin/python -m pip freeze > "$OUT/pip_freeze.txt"

step "3/6 checkpoint nics-efc/TaH-plus-0.6B @ $REVISION"
if [ ! -f "$MODEL/model.safetensors" ]; then
  .venv-tah/bin/huggingface-cli download nics-efc/TaH-plus-0.6B --revision "$REVISION" --local-dir "$MODEL"
fi
.venv-tah/bin/python - "$MODEL" "$KIT/checkpoint_sha256.json" <<'EOF'
import json, sys
from research.bandit_router.engine_run import model_hashes
got, expected = model_hashes(sys.argv[1]), json.load(open(sys.argv[2]))
bad = sorted(k for k in expected.keys() | got.keys() if got.get(k) != expected.get(k))
if bad:
    sys.exit(f"Checkpoint differs from KAIST's in: {bad}")
print(f"checkpoint OK ({len(got)} files match)")
EOF

step "4/6 tests (CPU, then GPU prefill)"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 .venv-tah/bin/python -m pytest -q -p no:cacheprovider \
  research/bandit_router/test_scaleout.py research/bandit_router/test_engine.py research/bandit_router/test_core.py \
  tah/engine/tests/test_engine.py 2>&1 | tee "$OUT/tests_cpu.txt" | tail -3
grep -q " failed" "$OUT/tests_cpu.txt" && fail "CPU tests failed (see $OUT/tests_cpu.txt)"
CUDA_VISIBLE_DEVICES=0 .venv-tah/bin/python -m pytest -q -p no:cacheprovider tah/engine/tests/test_prefill_tail.py \
  -m 'gpu and not slow' 2>&1 | tee "$OUT/tests_gpu.txt" | tail -3
CUDA_VISIBLE_DEVICES=0 .venv-tah/bin/python -m pytest -q -p no:cacheprovider \
  tah/engine/tests/test_prefill_tail.py::test_chunked_prefill_generation_graph_matches_eager 2>&1 | tee -a "$OUT/tests_gpu.txt" | tail -3
grep -q " failed" "$OUT/tests_gpu.txt" && fail "GPU tests failed (see $OUT/tests_gpu.txt)"

step "5/6 cross-machine check (3 known problems, about 5 minutes)"
rm -rf "$OUT/crosscheck"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv-tah/bin/python -u -m research.bandit_router.engine_run collect \
  --references "$KIT/crosscheck_references.jsonl" --output-dir "$OUT/crosscheck" --model "$MODEL" \
  --max-reference-tokens 1024 2>&1 | grep -E '^\{' | tail -2
CUDA_VISIBLE_DEVICES=0 .venv-tah/bin/python -u -m research.bandit_router.engine_run verify \
  --cache "$OUT/crosscheck/cache.pt" --model "$MODEL" --max-problems 0 2>&1 | grep -E '^\{'

step "6/6 packing the report"
tar -czf "$OUT/setup_report.tgz" -C "$OUT" setup.log gpu.txt commit.txt pip_freeze.txt tests_cpu.txt tests_gpu.txt \
  crosscheck/cache.pt crosscheck/cache.verification.json crosscheck/collection.json
ls -la "$OUT/setup_report.tgz"
echo
echo "SETUP OK. Send back: $OUT/setup_report.tgz"
