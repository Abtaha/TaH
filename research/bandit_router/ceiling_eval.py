"""Run an evaluation protocol with the ceiling engine (`ceiling.py`) instead of TaHEngine.

Everything else is the normal harness: `script/tah/evaluation/run_protocol.py` (resume, merge, output layout)
launches this file in place of `eval.py`, and this file runs `eval.py`'s main with `tah.engine.TaHEngine`
replaced by `CeilingEngine(strong_path=...)`. The replacement is made at import time, so the spawned job
processes of the harness get it too (the strong model path travels in the environment).

  .venv-tah/bin/python research/bandit_router/ceiling_eval.py --strong models/TaH-plus-1.7B \
      run --config research/bandit_router/eval/paper085/protocols/base/gsm8k.yaml --model_path models/TaH-plus-0.6B \
      --backend tah_engine --seed 42 --output_root OUT
  .venv-tah/bin/python script/tah/evaluation/run_protocol.py merge --output_root OUT
`--observe` before `--strong` keeps generation unchanged and only records the agreement counters (`ceiling.py`).
"""
import functools
import importlib.util
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
ENV, MODE = 'TAH_CEILING_STRONG', 'TAH_CEILING_MODE'

if os.environ.get(ENV):
    import tah.engine
    from research.bandit_router.ceiling import CeilingEngine
    tah.engine.TaHEngine = functools.partial(CeilingEngine, strong_path=os.environ[ENV],
                                             substitute=os.environ.get(MODE, 'substitute') == 'substitute')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    argv = sys.argv[1:]
    if '--eval_config' in argv:  # launched by run_protocol in place of eval.py
        if not os.environ.get(ENV):
            raise SystemExit(f'{ENV} is not set; start runs with --strong')
        eval_py = _load('tah_eval_script', REPO / 'script/tah/evaluation/eval.py')
        eval_py.main(eval_py._build_parser().parse_args(argv))
        return 0
    if argv[:1] == ['--observe']:  # measure agreement only; generation unchanged
        os.environ[MODE] = 'observe'
        argv = argv[1:]
    if len(argv) < 3 or argv[0] != '--strong':
        raise SystemExit(__doc__)
    strong = Path(argv[1]).resolve()
    if not (strong / 'config.json').exists():
        raise SystemExit(f'{strong} is not a checkpoint directory')
    os.environ[ENV] = str(strong)
    protocol = _load('tah_run_protocol', REPO / 'script/tah/evaluation/run_protocol.py')
    protocol.EVAL_SCRIPT = Path(__file__).resolve()
    sys.argv = [str(REPO / 'script/tah/evaluation/run_protocol.py'), *argv[2:]]
    return protocol.main()


if __name__ == '__main__':
    raise SystemExit(main())
