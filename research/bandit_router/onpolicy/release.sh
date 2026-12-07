#!/usr/bin/env bash
# Prepare an exported router for eval_vm2.sh (run from the repository root, then commit the two directories):
#
#   bash research/bandit_router/onpolicy/release.sh NAME MODEL_DIR THRESHOLD
#
# Copies MODEL_DIR's own files (iter_decider.bin, tah_config.json, export.json, and lora/ when the checkpoint
# has its own second-pass adapter) into
# research/bandit_router/onpolicy/checkpoints/NAME with sha256.txt, and writes
# research/bandit_router/eval/NAME/eval.yaml (the v2 router's eval recipe with the decider threshold THRESHOLD,
# the calibrate_generation value) and protocols/{gsm8k,math500}.yaml (the paper085 router protocols).
set -euo pipefail
NAME=${1:?usage: release.sh NAME MODEL_DIR THRESHOLD}; MODEL=${2:?}; THRESHOLD=${3:?}
CK=research/bandit_router/onpolicy/checkpoints/$NAME; EV=research/bandit_router/eval/$NAME
mkdir -p "$CK" "$EV/protocols"
cp "$MODEL"/iter_decider.bin "$MODEL"/tah_config.json "$MODEL"/export.json "$CK/"
FILES="iter_decider.bin tah_config.json export.json"
# A checkpoint with its own second-pass adapter (lora_second_pass.py export): lora/ is a real directory.
if [ -d "$MODEL/lora" ] && [ ! -L "$MODEL/lora" ]; then
  mkdir -p "$CK/lora"; cp "$MODEL"/lora/adapter_config.json "$MODEL"/lora/adapter_model.safetensors "$CK/lora/"
  FILES="$FILES lora/adapter_config.json lora/adapter_model.safetensors"
fi
(cd "$CK" && sha256sum $FILES > sha256.txt)
.venv-tah/bin/python - "$NAME" "$THRESHOLD" "$EV" <<'PY'
import sys, yaml
from pathlib import Path
name, threshold, ev = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
src = Path('research/bandit_router/eval/paper085')
text = (src / 'eval_tah_bandit_v2_085.yaml').read_text()
config = yaml.safe_load(text)
old = config['iter_decider_kwargs']['threshold']
lines = [l if not l.strip().startswith('threshold:') else
         l.split('threshold:')[0] + f'threshold: {threshold!r}  # {name}: bf16 threshold from calibrate_generation.py '
         "(two-pass share matched to eval_tah_085.yaml's on own generations)" for l in text.splitlines()]
(ev / 'eval.yaml').write_text('\n'.join(lines) + '\n')
assert yaml.safe_load((ev / 'eval.yaml').read_text())['iter_decider_kwargs']['threshold'] == threshold
for bench in ('gsm8k', 'math500'):
    protocol = yaml.safe_load((src / 'protocols/router' / f'{bench}.yaml').read_text())
    protocol['name'] = f'{name}_{bench}'
    protocol['description'] = f'paper085 router protocol ({bench}) for {name}, matched two-pass share'
    protocol['eval_config'] = '../eval.yaml'
    (ev / 'protocols' / f'{bench}.yaml').write_text(yaml.safe_dump(protocol, sort_keys=False))
print(f'{ev}: threshold {old} -> {threshold}')
PY
ls -la "$CK" "$EV" "$EV/protocols"
