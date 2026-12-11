#!/usr/bin/env python3
"""Named steps that regenerate the chapter's data. No arguments list the steps.

    reproduce.sh ceiling [--output-root DIR]            GPU: validation check, then the ceiling run on GSM8K and MATH500 (seed 42)
    reproduce.sh agreement [--output-root DIR]          GPU: observe-mode runs of five checkpoints on the first 400 GSM8K problems
    reproduce.sh onpolicy [--output-root DIR]           GPU: the router answers 4,000 training problems; teacher pass, collection, router retraining
    reproduce.sh capacity [--output-root DIR]           GPU: re-derive the decisions for the original decider; capacity test (200 problems, 30 epochs)
    reproduce.sh scaling [--output-root DIR]            GPU: adapter training on 200 / 800 / 1,600 / 3,595 problems
    reproduce.sh distill NAME [--output-root DIR]       GPU: teacher pass and adapter training of NAME (distilled_1p7b, distilled_8b, restyled_8b)
    reproduce.sh evaluate NAME SEED [--output-root DIR] GPU: GSM8K and MATH500 of a checkpoint (NAME: distilled_1p7b, distilled_8b, restyled_8b, onpolicy, rl)
    reproduce.sh longcap [--output-root DIR]            GPU: original, router and 8B-distilled checkpoint at 16,384 new tokens (seed 42)
    reproduce.sh rl [--output-root DIR]                 GPU: problem pool, 24 steps of sequence-level RL, export
    reproduce.sh mechanism [--data-root DIR]            CPU: probability mass of the teachers on hesitation words
    reproduce.sh curate [--data-root DIR]               CPU: curate.py from the outputs, then analyze.py

STEP --dry-run prints the exact commands without running them. Runs are written below DIR (default
data/engine/second-pass, outside the curated data/); `curate --data-root` reads the registered outputs, by default
/mnt/windows/TaH-data. Order: chapter 3 (checkpoint, problem lists), onpolicy, then distill / capacity / scaling /
rl as needed, evaluate for each checkpoint and seed, ceiling, agreement, longcap, curate. The decider that
goes with each new adapter (rewards recomputed under the adapter, router retraining, export, threshold calibration
to the original's second-pass share; research/bandit_router/README.md, item 9) is built after `distill`; the resulting
checkpoints are committed under research/bandit_router/onpolicy/checkpoints/ and the benchmarks
are run with the protocols of research/bandit_router/eval/<checkpoint>/protocols/.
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
SEEDS = (42, 1234, 2024)
BASE, ROUTER = 'models/TaH-plus-0.6B', 'models/TaH-plus-0.6B-bandit-v2'
STRONG = 'models/TaH-plus-1.7B'
# NAME -> (checkpoint directory below models/, internal name used in eval/ and data/runs.json)
CHECKPOINTS = {'distilled_1p7b': 'TaH-plus-0.6B-bandit-alt-r1', 'distilled_8b': 'TaH-plus-0.6B-bandit-alt-q8',
               'restyled_8b': 'TaH-plus-0.6B-bandit-alt-q8s', 'onpolicy': 'TaH-plus-0.6B-bandit-onpolicy-r1',
               'rl': 'TaH-plus-0.6B-bandit-rl'}
AGREEMENT = {'base': BASE, 'router_v2': ROUTER, 'alt-r1': 'models/TaH-plus-0.6B-bandit-alt-r1',
             'alt-q8': 'models/TaH-plus-0.6B-bandit-alt-q8', 'alt-q8s': 'models/TaH-plus-0.6B-bandit-alt-q8s'}
# adapter rounds: teacher directory, adapter data, epochs, exported adapter checkpoint
ROUNDS = {'distilled_1p7b': dict(teacher='teacher', finished=False, epochs=2, adapter='models/TaH-plus-0.6B-bandit-v2-lora'),
          'distilled_8b': dict(teacher='teacher_qwen3_8b', finished=True, epochs=4, adapter='models/TaH-plus-0.6B-bandit-v2-lora-q8'),
          'restyled_8b': dict(teacher='teacher_q8_restyled', finished=True, epochs=4, adapter='models/TaH-plus-0.6B-bandit-v2-lora-q8s')}
LONGCAP = (('base', BASE), ('router', ROUTER), ('alt_q8', 'models/TaH-plus-0.6B-bandit-alt-q8'))
BENCH = ('gsm8k', 'math500')


def read(name):
    return json.loads((ROOT / 'data' / name).read_text())


def hours(x):
    return f'{x:.1f} h'


def listing():
    runs = read('runs.json')['runs']
    ce, ag, cap, dist, rl = (read(n) for n in ('ceiling_engine.json', 'agreement.json', 'capacity.json',
                                               'distillation_offline.json', 'rl_training.json'))
    per = {}
    for r in runs.values():
        if r['variant'] in CHECKPOINTS:
            per[(r['variant'], r['seed'])] = per.get((r['variant'], r['seed']), 0) + r['wall_seconds'] / 3600
    longcap = sum(r['wall_seconds'] for r in runs.values() if r['variant'].endswith('_16k')) / 3600
    rl_hours = sum(s['seconds'] for s in rl['steps']) / 3600
    print(f"ceiling: ceiling_check.py (8 questions, greedy), then ceiling_eval.py --strong {STRONG} on GSM8K and MATH500 with the "
          f"original's protocols, seed 42; {hours((ce['gsm8k']['wall_seconds'] + ce['math500']['wall_seconds']) / 3600)}, one RTX 3090; "
          f"writes OUT/ceiling/{{gsm8k,math500}}_seed42")
    print(f"agreement: ceiling_eval.py --observe on the first 400 GSM8K problems for {len(AGREEMENT)} checkpoints (seed 42); "
          f"{hours(sum(v['wall_seconds'] for v in ag.values()) / 3600)}, one RTX 3090; writes OUT/agreement/NAME")
    print(f"onpolicy: onpolicy/run_onpolicy.sh: the router answers 4,000 training problems, TaH+ 1.7B teacher pass, collection "
          f"({hours(rl['onpolicy_collection']['seconds_this_run'] / 3600)}), packing, router retraining; one RTX 3090; writes OUT/onpolicy_r1")
    print(f"capacity: lora_second_pass.py data, redecide.py with the original decider (threshold 0.85), lora_fast.py train --loss top1 and "
          f"--loss topk on 200 problems for 30 epochs; {hours((cap['top1']['training_seconds'] + cap['topk']['training_seconds']) / 3600)}, "
          f"one RTX 3090; writes OUT/capacity/{{top1,topk}}")
    print(f"scaling: lora_fast.py train on 200 / 800 / 1,600 / 3,595 problems, 3 epochs, 400 validation problems; "
          f"{hours(sum(cap[k]['training_seconds'] for k in ('n200', 'n800', 'n1600', 'n3595')) / 3600)}, one RTX 3090; writes OUT/capacity/scaling/nN")
    print(f"distill NAME: teacher pass (Qwen3-8B with teacher_hf.py; teacher_restyle.py for the restyled teacher), lora_second_pass.py data and train, "
          f"export; adapter training {min(d['training_seconds'] for d in dist.values()) / 60:.0f}-{max(d['training_seconds'] for d in dist.values()) / 60:.0f} min "
          f"(teacher passes and the decider retraining come on top); one RTX 3090; writes OUT/NAME")
    print(f"evaluate NAME SEED: run_protocol.py run + merge on GSM8K and MATH500 for NAME; {hours(min(per.values()))}-{hours(max(per.values()))} "
          f"per checkpoint and seed (measured; the on-policy checkpoint ran on a second machine); writes OUT/NAME/NAME_BENCH_seedSEED")
    print(f"longcap: run_protocol.py run + merge with max_new_tokens 16,384 for the original, the router and the 8B-distilled checkpoint "
          f"on GSM8K and MATH500, seed 42; {hours(longcap)}, one RTX 3090; writes OUT/longcap/")
    print(f"rl: rl_router.py pool, train ({rl['settings']['steps']} steps of {rl['settings']['problems']} problems x {rl['settings']['group']} answers) and export; "
          f"{hours(rl_hours)}, one RTX 3090; writes OUT/rl")
    print('mechanism: scripts/hesitation_mass.py, 300 answers, CPU, about a minute; writes OUT/mechanism/hesitation_mass.json')
    print('curate: curate.py from the outputs, then analyze.py; under a minute, CPU; writes data/, README.md, tables/')
    print(f'Seeds: {", ".join(map(str, SEEDS))} (42 for the ceiling, agreement, 16,384-token and restyled runs). '
          'Use STEP [NAME] [SEED] --dry-run for exact commands. No work executed.')


def plan(step, name, seed, out, data_root, refs):
    run = lambda *a: ([PY, *a], True)
    cpu = lambda *a: ([PY, *a], False)
    sh = lambda *a: (list(a), True)
    harness = 'script/tah/evaluation/run_protocol.py'
    onp = out / 'onpolicy_r1'
    if step == 'ceiling':
        commands = [run('-m', f'{MOD}.ceiling_check', '--model', BASE, '--strong', STRONG, '--config', f'{BR}/eval/paper085/eval_tah_085.yaml')]
        for b in BENCH:
            root = out / 'ceiling' / f'{b}_seed42'
            commands.append(run(f'{BR}/ceiling_eval.py', '--strong', STRONG, 'run', '--config', f'{BR}/eval/paper085/protocols/base/{b}.yaml',
                                '--model_path', BASE, '--backend', 'tah_engine', '--seed', '42', '--output_root', str(root)))
            commands.append(cpu(harness, 'merge', '--output_root', str(root)))
        return commands
    if step == 'agreement':
        commands = []
        for n, model in AGREEMENT.items():
            root = out / 'agreement' / n
            commands.append(run(f'{BR}/ceiling_eval.py', '--observe', '--strong', STRONG, 'run', '--config', f'{BR}/eval/ceiling/agreement/{n}.yaml',
                                '--model_path', model, '--backend', 'tah_engine', '--seed', '42', '--output_root', str(root)))
            commands.append(cpu(harness, 'merge', '--output_root', str(root)))
        return commands
    if step == 'onpolicy':
        return [sh('bash', f'{BR}/onpolicy/run_onpolicy.sh', str(onp))]
    if step in ('capacity', 'scaling'):
        cap = out / 'capacity'
        data, data85 = cap / 'data_all.pt', cap / 'data_base085.pt'
        prep = [cpu('-m', f'{MOD}.lora_second_pass', 'data', '--run-dir', str(onp), '--output', str(data)),
                run('-m', f'{MOD}.redecide', '--data', str(data), '--model', BASE, '--threshold', '0.85', '--output', str(data85))]
        common = ['--data', str(data85), '--teacher-dir', str(onp / 'teacher'), '--model', BASE, '--lr', '2e-4', '--positions-per-step', '512', '--loss', 'top1']
        if step == 'capacity':
            return prep + [run('-m', f'{MOD}.lora_fast', 'train', *common[:-2], '--loss', loss, '--output-dir', str(cap / loss), '--train-problems', '200',
                               '--eval-train', '--epochs', '30', '--validation-limit', '100', '--log-every', '50', '--eval-every', '1' if loss == 'top1' else '5')
                           for loss in ('top1', 'topk')]
        return prep + [run('-m', f'{MOD}.lora_fast', 'train', *common, '--output-dir', str(cap / 'scaling' / f'n{n}'), '--train-problems', str(n),
                           '--epochs', '3', '--log-every', '100') for n in (200, 800, 1600, 3595)]
    if step == 'distill':
        r = ROUNDS[name]
        d = out / name
        commands = []
        if name != 'distilled_1p7b':
            commands.append(run('-m', f'{MOD}.teacher_hf', '--references', str(onp / 'references.jsonl'), '--teacher', 'models/Qwen3-8B',
                                '--output-dir', str(onp / 'teacher_qwen3_8b')))
        if name == 'restyled_8b':
            commands.append(cpu('-m', f'{MOD}.teacher_restyle', '--strong', str(onp / 'teacher_qwen3_8b'), '--style', str(onp / 'teacher'),
                                '--output-dir', str(onp / 'teacher_q8_restyled')))
        commands.append(cpu('-m', f'{MOD}.lora_second_pass', 'data', '--run-dir', str(onp), '--output', str(d / 'data.pt'),
                            *(['--finished-only'] if r['finished'] else [])))
        commands.append(run('-m', f'{MOD}.lora_second_pass', 'train', '--data', str(d / 'data.pt'), '--teacher-dir', str(onp / r['teacher']),
                            '--model', ROUTER, '--output-dir', str(d / 'train'), '--epochs', str(r['epochs']), '--lr', '5e-5',
                            '--positions-per-step', '2048'))
        commands.append(cpu('-m', f'{MOD}.lora_second_pass', 'export', '--adapter', str(d / 'train' / 'adapter_best.pt'), '--base-model', ROUTER,
                            '--output-dir', r['adapter']))
        return commands
    if step == 'evaluate':
        model = CHECKPOINTS[name]
        commands = []
        for b in BENCH:
            root = out / name / f'{model}_{b}_seed{seed}'
            commands.append(run(harness, 'run', '--config', f'{BR}/eval/{model}/protocols/{b}.yaml', '--model_path', f'models/{model}',
                                '--backend', 'tah_engine', '--seed', str(seed), '--output_root', str(root), '--logger_level', 'WARNING'))
            commands.append(cpu(harness, 'merge', '--output_root', str(root)))
        return commands
    if step == 'longcap':
        commands = []
        for label, model in LONGCAP:
            for b in BENCH:
                root = out / 'longcap' / f'{label}_{b}_seed42'
                commands.append(run(harness, 'run', '--config', f'{BR}/eval/longcap/{label}/{b}.yaml', '--model_path', model, '--backend',
                                    'tah_engine', '--seed', '42', '--output_root', str(root), '--logger_level', 'WARNING'))
                commands.append(cpu(harness, 'merge', '--output_root', str(root)))
        return commands
    if step == 'rl':
        rl = out / 'rl'
        s = read('rl_training.json')['settings']
        return [cpu('-m', f'{MOD}.rl_router', 'pool', '--onpolicy', str(onp), '--references', str(refs), '--output', str(rl / 'pool.jsonl')),
                run('-m', f'{MOD}.rl_router', 'train', '--pool', str(rl / 'pool.jsonl'), '--model', ROUTER, '--output-dir', str(rl / 'train'),
                    '--steps', str(s['steps']), '--problems', str(s['problems']), '--group', str(s['group']), '--max-new-tokens', str(s['max_new_tokens']),
                    '--tau', str(s['tau']), '--beta', str(s['beta']), '--lr', str(s['lr']), '--batch-size', str(s['batch_size']),
                    '--memory-fraction', str(s['memory_fraction']), '--seed', str(s['seed'])),
                cpu('-m', f'{MOD}.rl_router', 'export', '--state', str(rl / 'train' / f"router_step{s['steps']}.pt"), '--base-model', ROUTER,
                    '--threshold', str(0.359375), '--output-dir', f'models/{CHECKPOINTS["rl"]}')]
    if step == 'mechanism':
        return [cpu('report/4-second-pass/scripts/hesitation_mass.py', '--data-root', str(data_root), '--output', str(out / 'mechanism' / 'hesitation_mass.json'))]
    return [cpu('report/4-second-pass/scripts/curate.py', '--data-root', str(data_root)), cpu('report/4-second-pass/analyze.py')]


def main():
    steps = ['ceiling', 'agreement', 'onpolicy', 'capacity', 'scaling', 'distill', 'evaluate', 'longcap', 'rl', 'mechanism', 'curate']
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', nargs='?', choices=steps)
    parser.add_argument('args', nargs='*', help='distill: NAME; evaluate: NAME SEED')
    parser.add_argument('--output-root', type=Path, default=REPO / 'data/engine/second-pass')
    parser.add_argument('--data-root', type=Path, default=Path('/mnt/windows/TaH-data'))
    parser.add_argument('--references', type=Path, default=REPO / 'data/engine/bandit-router/references.jsonl',
                        help='the 10,000 training problems written by chapter 3 `reproduce.sh problems`')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not args.step:
        listing()
        return
    name, seed = None, None
    if args.step == 'distill':
        if len(args.args) != 1 or args.args[0] not in ROUNDS:
            parser.error(f'distill needs NAME: {", ".join(ROUNDS)}')
        name = args.args[0]
    elif args.step == 'evaluate':
        if len(args.args) != 2 or args.args[0] not in CHECKPOINTS or not args.args[1].isdigit() or int(args.args[1]) not in SEEDS:
            parser.error(f'evaluate needs NAME ({", ".join(CHECKPOINTS)}) and SEED ({", ".join(map(str, SEEDS))})')
        name, seed = args.args[0], int(args.args[1])
    elif args.args:
        parser.error(f'{args.step} takes no arguments')
    out = args.output_root.resolve()
    if out == ROOT or out.is_relative_to(ROOT):
        parser.error('Keep full run outputs outside the chapter directory')
    commands = plan(args.step, name, seed, out, args.data_root, args.references)
    for command, _ in commands:
        print(shlex.join(command), flush=True)
    print('Then run `reproduce.sh curate` (CPU) to refresh data/ and the tables.' if args.step != 'curate' else
          'Writes data/, README.md and tables/.', flush=True)
    if args.dry_run:
        return
    for command, gpu in commands:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES=args.gpu if gpu else '')
        subprocess.run(command, cwd=REPO, env=env, check=True)


if __name__ == '__main__':
    main()
