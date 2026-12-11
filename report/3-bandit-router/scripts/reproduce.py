#!/usr/bin/env python3
"""Named steps that regenerate the chapter's data. No arguments list the steps.

    reproduce.sh problems [--output-root DIR]   CPU+network: select the 11,000 MoT math problems (seed 42), split 10,000 / 1,000
    reproduce.sh train [--output-root DIR]      GPU+CPU: teacher pass, collection, packing, training, held-out evaluation
    reproduce.sh export [--output-root DIR]     CPU: export the trained router as a checkpoint (models/TaH-plus-0.6B-bandit-v2)
    reproduce.sh parity [--output-root DIR]     GPU+CPU: engine run of the exported checkpoint on 16 held-out problems, parity_engine compare
    reproduce.sh calibrate [--output-root DIR]  GPU: bisect the router threshold to the decider's two-pass share (0.85)
    reproduce.sh benchmarks SEED [--output-root DIR]  GPU: decider and router on the 11 benchmark groups (run + merge)
    reproduce.sh benchmarks_r3 [SEED] [--output-root DIR]  GPU: R3, GSM8K at seeds 101-109 (all nine, or one), decider and router (run + merge)
    reproduce.sh curate [--data-root DIR]       CPU: curate.py from the outputs, then analyze.py

STEP --dry-run prints the exact commands without running them. Runs are written below DIR (default
data/engine/bandit-router, outside the curated data/); `curate --data-root` reads the registered
outputs, by default /mnt/windows/TaH-data. Order: problems, train, export, parity, calibrate (edit the chosen threshold
into eval_tah_bandit_v2_085.yaml), benchmarks for each seed, curate.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
PY = '.venv-tah/bin/python'
BR = 'research/bandit_router'
MOD = 'research.bandit_router'
PROTOCOLS = f'{BR}/eval/paper085/protocols'
SEEDS = (42, 1234, 2024)
R3_SEEDS = tuple(range(101, 110))
GROUPS = ('gsm8k', 'math500', 'amc23', 'olympiadbench', 'aime25', 'gpqa', 'mmlu_stem',
          'tah2_humaneval_plus', 'tah2_mbpp_plus', 'humaneval_plus', 'mbpp_plus')
MODELS = {'base': 'models/TaH-plus-0.6B', 'router': 'models/TaH-plus-0.6B-bandit-v2'}
# Problem lists (written by the `problems` step): 10,000 training/validation and 1,000 held-out problems,
# the first 10,000 and the last 1,000 of one seeded selection of 11,000.
REFS_SHA256 = 'd5d2b3b9c07c1d2c3b271fcd4509af3667561272e99345dffa6c5f4359d4571f'
TEST_REFS_SHA256 = '38a6edc988b11ea4d2d49f52e91453df2ee46e4cc1505108f34f9429aca0dc06'
SELECTED = 'decider_warm_teacher_logistic'


def hours(x):
    return f'{x:.1f} h'


def listing():
    print('problems: prepare_math.py selects 11,000 problems from open-r1/Mixture-of-Thoughts (math, seed 42, '
          'solutions up to 4,096 tokens, overlap-screened against GSM8K and MATH500), splits 10,000 / 1,000 and checks '
          'the SHA-256 of both lists; CPU and network; writes OUT/references.jsonl, OUT/references_test.jsonl')
    runs = json.loads((ROOT / 'data/benchmarks/runs.json').read_text())['runs']
    per_seed = {}
    r3_hours = sum(r['wall_seconds'] for r in json.loads((ROOT / 'data/benchmarks/runs_r3.json').read_text())['runs'].values()) / 3600
    for r in runs.values():
        per_seed[r['seed']] = per_seed.get(r['seed'], 0) + r['wall_seconds'] / 3600
    t = json.loads((ROOT / 'data/runtimes.json').read_text())
    print(f"train: teacher pass ({t['teacher_pass_hours']:g} h), collection ({t['collection_hours']:g} h), packing "
          f"({t['pack_minutes']:g} min), training of the selected router ({t['training_decider_warm_minutes']:.0f} min; "
          f"the whole twelve-router sweep took {t['training_sweep_hours']:g} h), held-out collection and evaluation; "
          f"one 24 GB GPU; writes OUT/ (training, evaluation/test.json)")
    print('export: export_decider.py, minutes, CPU; writes models/TaH-plus-0.6B-bandit-v2/ (export.json)')
    print('parity: engine_run collect of the exported checkpoint on 16 held-out problems (a few minutes, GPU), then '
          'parity_engine.py compare (CPU); writes OUT/math10k_v2/parity/parity.json')
    print(f"calibrate: calibrate_generation.py, 256 questions, 5 bisection steps, about {t['calibration_minutes']:g} min; "
          f"GPU; writes OUT/calibration085/threshold.json")
    print(f"benchmarks SEED: decider and router on 11 groups, {hours(min(per_seed.values()))}-{hours(max(per_seed.values()))} "
          f"per seed (measured; about {hours(sum(per_seed.values()))} for three seeds); one RTX 3090; writes "
          f"OUT/thr085/{{base,router}}_GROUP_seedSEED/")
    print(f"benchmarks_r3 [SEED]: R3 (report/PROTOCOL.md), GSM8K only, seeds {R3_SEEDS[0]}-{R3_SEEDS[-1]}, decider and router, "
          f"{hours(r3_hours)} for the nine seeds (measured), one RTX 3090; writes OUT/thr085/{{base,router}}_gsm8k_seedSEED/")
    print('fixed_depth: TaH+ 0.6B with the decider forced to one pass (threshold 1.0) and to two passes (threshold '
          '-1.0) on MATH500 (always-1 also on GSM8K), seed 42; about 3.5 h, one RTX 3090; writes OUT/fixed_depth/{always1,always2}_GROUP_seed42/')
    print('second_pass: second_pass_analysis.py and entropy_overlap.py on the held-out pack written by train (when a '
          'second pass helps; overlap of router and entropy picks by budget); a few minutes, CPU; writes '
          'OUT/math10k_v2/second_pass/{second_pass,entropy_overlap}.json')
    print('curate: curate.py from the outputs, then analyze.py; under a minute, CPU; writes data/, README.md, tables/, figures/')
    print(f'Registered seeds: {", ".join(map(str, SEEDS))} (R3: {R3_SEEDS[0]}-{R3_SEEDS[-1]}). Use STEP [SEED] --dry-run for exact commands. No work executed.')


def plan(step, seed, out, data_root):
    run = lambda *a: ([PY, *a], True)
    cpu = lambda *a: ([PY, *a], False)
    train, test = out / 'math10k_v2', out / 'math10k_test_v2'
    REFS, TEST_REFS = str(out / 'references.jsonl'), str(out / 'references_test.jsonl')
    if step == 'problems':
        full = out / 'prep' / 'references11k.jsonl'
        split = (f'head -n 10000 {shlex.quote(str(full))} > {shlex.quote(REFS)} && '
                 f'tail -n 1000 {shlex.quote(str(full))} > {shlex.quote(TEST_REFS)} && '
                 f'echo "{REFS_SHA256}  {REFS}" | sha256sum -c && echo "{TEST_REFS_SHA256}  {TEST_REFS}" | sha256sum -c')
        return [cpu('-m', f'{MOD}.prepare_math', '--output', str(full), '--count', '11000',
                    '--max-reference-tokens', '4096', '--seed', '42'),
                (['bash', '-c', split], False)]
    if step == 'train':
        collect = ['-m', f'{MOD}.engine_run', 'collect', '--model', MODELS['base'], '--seed', '42',
                   '--max-reference-tokens', '4096', '--keep-mode', 'uniform', '--keep-rate', '0.25',
                   '--validation-keep-rate', '0.25', '--batch-size', '32', '--cuda-graphs', '--kv-pool-gb', '18']
        env = ['env', 'STAGES=all', f'TRAINS={SELECTED}', 'PENALTIES=0 0.05 0.2']
        return [
            run('-m', f'{MOD}.teacher', '--references', TEST_REFS, '--output-dir', str(test / 'teacher')),
            run(*collect, '--references', TEST_REFS, '--output-dir', str(test), '--teacher-dir', str(test / 'teacher')),
            cpu('-m', f'{MOD}.pack_v2', '--run-dir', str(test), '--references', TEST_REFS, '--output-dir',
                str(test / 'packed'), '--split', 'none'),
            run('-m', f'{MOD}.teacher', '--references', REFS, '--output-dir', str(out / 'teacher')),
            (env + ['bash', f'{BR}/vm2/run_v2.sh', REFS, str(out / 'teacher'), str(train), str(test / 'packed')], True)]
    if step == 'export':
        return [cpu('-m', f'{MOD}.export_decider', '--router', str(train / 'train' / SELECTED / 'lambda_0.2.pt'),
                    '--data', str(train / 'packed'), '--held-out', str(test / 'packed'),
                    '--output-dir', MODELS['router'])]
    if step == 'parity':
        p = train / 'parity'
        return [cpu('-m', f'{MOD}.parity_engine', 'subset', '--references', TEST_REFS, '--problems', '16',
                    '--output', str(p / 'references.jsonl')),
                run('-m', f'{MOD}.engine_run', 'collect', '--references', str(p / 'references.jsonl'),
                    '--output-dir', str(p / 'run'), '--model', MODELS['router'], '--imitation-threshold', '0.484375',
                    '--max-reference-tokens', '4096', '--batch-size', '16', '--cuda-graphs', '--kv-pool-gb', '6',
                    '--keep-mode', 'all', '--seed', '42', '--teacher-dir', str(test / 'teacher')),
                cpu('-m', f'{MOD}.parity_engine', 'compare', '--run-dir', str(p / 'run'), '--references',
                    str(p / 'references.jsonl'), '--router', str(train / 'train' / SELECTED / 'lambda_0.2.pt'),
                    '--threshold', '0.484375', '--output', str(p / 'parity.json'))]
    if step == 'calibrate':
        return [run('-m', f'{MOD}.calibrate_generation', '--references', REFS,
                    '--base-config', f'{BR}/eval/paper085/eval_tah_085.yaml', '--router-model', MODELS['router'],
                    '--router-config', f'{BR}/eval/paper085/eval_tah_bandit_v2_085.yaml',
                    '--output', str(out / 'calibration085' / 'threshold.json'),
                    '--low', '0.3', '--high', '0.484375', '--steps', '5')]
    if step == 'benchmarks':
        commands = []
        for who in ('base', 'router'):
            for group in GROUPS:
                root = out / 'thr085' / f'{who}_{group}_seed{seed}'
                commands.append(run('script/tah/evaluation/run_protocol.py', 'run', '--config',
                                    f'{PROTOCOLS}/{who}/{group}.yaml', '--model_path', MODELS[who], '--backend',
                                    'tah_engine', '--seed', str(seed), '--output_root', str(root),
                                    '--logger_level', 'WARNING'))
                commands.append(cpu('script/tah/evaluation/run_protocol.py', 'merge', '--output_root', str(root)))
        return commands
    if step == 'benchmarks_r3':
        commands = []
        for seed_ in ([seed] if seed else R3_SEEDS):
            for who in ('base', 'router'):
                root = out / 'thr085' / f'{who}_gsm8k_seed{seed_}'
                commands.append(run('script/tah/evaluation/run_protocol.py', 'run', '--config',
                                    f'{PROTOCOLS}/{who}/gsm8k.yaml', '--model_path', MODELS[who], '--backend',
                                    'tah_engine', '--seed', str(seed_), '--output_root', str(root),
                                    '--logger_level', 'WARNING'))
                commands.append(cpu('script/tah/evaluation/run_protocol.py', 'merge', '--output_root', str(root)))
        return commands
    if step == 'fixed_depth':
        commands = []
        for who in ('always1', 'always2'):
            for group in ('gsm8k', 'math500') if who == 'always1' else ('math500',):
                root = out / 'fixed_depth' / f'{who}_{group}_seed42'
                commands.append(run('script/tah/evaluation/run_protocol.py', 'run', '--config',
                                    f'{BR}/eval/fixed_depth/protocols/{who}/{group}.yaml', '--model_path', MODELS['base'],
                                    '--backend', 'tah_engine', '--seed', '42', '--output_root', str(root),
                                    '--logger_level', 'WARNING'))
                commands.append(cpu('script/tah/evaluation/run_protocol.py', 'merge', '--output_root', str(root)))
        return commands
    if step == 'second_pass':
        return [cpu('-m', f'{MOD}.second_pass_analysis', '--data', str(test / 'packed'),
                    '--router', str(train / 'train' / SELECTED / 'lambda_0.2.pt'),
                    '--output', str(train / 'second_pass' / 'second_pass.json')),
                cpu('-m', f'{MOD}.entropy_overlap', '--data', str(test / 'packed'),
                    '--router', str(train / 'train' / SELECTED / 'lambda_0.2.pt'),
                    '--output', str(train / 'second_pass' / 'entropy_overlap.json'))]
    return [cpu('report/3-bandit-router/scripts/curate.py', '--data-root', str(data_root)),
            cpu('report/3-bandit-router/analyze.py')]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', nargs='?', choices=['problems', 'train', 'export', 'parity', 'calibrate', 'benchmarks', 'fixed_depth', 'second_pass',
                                                     'benchmarks_r3', 'curate'])
    parser.add_argument('seed', nargs='?', type=int)
    parser.add_argument('--output-root', type=Path, default=REPO / 'data/engine/bandit-router')
    parser.add_argument('--data-root', type=Path, default=Path('/mnt/windows/TaH-data'))
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not args.step:
        listing()
        return
    if args.step == 'benchmarks' and args.seed not in SEEDS:
        parser.error(f'benchmarks needs a registered seed: {", ".join(map(str, SEEDS))}')
    if args.step == 'benchmarks_r3' and args.seed is not None and args.seed not in R3_SEEDS:
        parser.error(f'benchmarks_r3 takes a seed of {R3_SEEDS[0]}-{R3_SEEDS[-1]} (or none for all nine)')
    out = args.output_root.resolve()
    if out == ROOT or out.is_relative_to(ROOT):
        parser.error('Keep full run outputs outside the chapter directory')
    commands = plan(args.step, args.seed, out, args.data_root)
    for command, _ in commands:
        print(shlex.join(command), flush=True)
    if args.step == 'calibrate':
        print('Then put the chosen threshold into eval_tah_bandit_v2_085.yaml (iter_decider_kwargs.threshold).', flush=True)
    print('Then run `reproduce.sh curate` (CPU) to refresh data/ and the tables.' if args.step != 'curate' else
          'Writes data/, README.md, tables/ and figures/.', flush=True)
    if args.dry_run:
        return
    for command, gpu in commands:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES=args.gpu if gpu else '')
        subprocess.run(command, cwd=REPO, env=env, check=True)


if __name__ == '__main__':
    main()
