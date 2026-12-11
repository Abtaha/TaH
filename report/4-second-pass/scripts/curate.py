#!/usr/bin/env python3
"""CPU-only curation of chapter 4 (second pass of TaH+ 0.6B) into data/.

Reads the final outputs named below (all stay outside the repository) and writes the compact tables that
analyze.py needs, plus MANIFEST.json (source paths and SHA256 of every input, checkpoint hashes, environment,
git commit, seeds).

    .venv-tah/bin/python report/4-second-pass/scripts/curate.py [--data-root /mnt/windows/TaH-data]

Outputs under data/:
  samples.csv.xz               one row per generated answer of every run used (variant, benchmark, seed, problem, correct, tokens, capped)
  runs.json                    per-run settings (threshold, token cap, model, seed, source) and their caps
  agreement.json               observe-mode counters of the agreement runs (first 400 GSM8K problems)
  ceiling_engine.json          cost and validation of the ceiling engine (restarts, tokens, wall time, validation check)
  capacity.json                capacity test and data-scaling logs of the adapter training
  distillation_offline.json    offline validation metrics of the three distilled adapters (training logs)
  mechanism/hesitation_mass.json  probability the teachers give to hesitation words (scripts/hesitation_mass.py)
  rl_training.json             sequence-level RL settings and per-step log, on-policy collection counters
  paper.json                   published numbers used in the discussion (Table 7 of the TaH paper)
"""
import argparse
import csv
import glob
import hashlib
import importlib.metadata
import io
import json
import lzma
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = ROOT / 'data'
sys.path.insert(0, str(ROOT / 'scripts'))
BENCH = ('gsm8k', 'math500')
SEEDS = (42, 1234, 2024)
CAP = {'gsm8k': 4096, 'math500': 8192}

# variant -> (directory under the data root, run directory name pattern, seeds, threshold, model directory, cap override)
R2 = 'r2_06b'
VARIANTS = {
    'original':         (f'{R2}/thr085', 'base_{b}_seed{s}', SEEDS, 0.85, 'TaH-plus-0.6B', None),
    'router':           (f'{R2}/thr085', 'router_{b}_seed{s}', SEEDS, 0.38671875, 'TaH-plus-0.6B-bandit-v2', None),
    'distilled_1p7b':   (f'{R2}/alt_r1', 'TaH-plus-0.6B-bandit-alt-r1_{b}_seed{s}', SEEDS, 0.703125, 'TaH-plus-0.6B-bandit-alt-r1', None),
    'distilled_8b':     (f'{R2}/alt_q8', 'TaH-plus-0.6B-bandit-alt-q8_{b}_seed{s}', SEEDS, 0.9765625, 'TaH-plus-0.6B-bandit-alt-q8', None),
    'restyled_8b':      (f'{R2}/alt_q8s', 'TaH-plus-0.6B-bandit-alt-q8s_{b}_seed{s}', (42,), 0.94140625, 'TaH-plus-0.6B-bandit-alt-q8s', None),
    'onpolicy':         ('eval_onpolicy_r1', 'TaH-plus-0.6B-bandit-onpolicy-r1_{b}_seed{s}', SEEDS, 0.451171875,
                         'TaH-plus-0.6B-bandit-onpolicy-r1', None),
    'rl':               (f'{R2}/rl', 'TaH-plus-0.6B-bandit-rl_{b}_seed{s}', SEEDS, 0.359375, 'TaH-plus-0.6B-bandit-rl', None),
    'ceiling':          (f'{R2}/ceiling', '{b}_seed{s}', (42,), 0.85, 'TaH-plus-0.6B', None),
    'original_16k':     (f'{R2}/longcap', 'base_{b}_seed{s}', (42,), 0.85, 'TaH-plus-0.6B', 16384),
    'router_16k':       (f'{R2}/longcap', 'router_{b}_seed{s}', (42,), 0.38671875, 'TaH-plus-0.6B-bandit-v2', 16384),
    'distilled_8b_16k': (f'{R2}/longcap', 'alt_q8_{b}_seed{s}', (42,), 0.9765625, 'TaH-plus-0.6B-bandit-alt-q8', 16384),
}
AGREEMENT = {'original': 'base', 'router': 'router_v2', 'distilled_1p7b': 'alt-r1', 'distilled_8b': 'alt-q8'}
AGREEMENT_EXTRA = {'restyled_8b': 'alt-q8s'}
ADAPTER_ROUNDS = {'distilled_1p7b': ('lora_second_pass_20261207', 'TaH+ 1.7B', 'all answers of the router, including capped ones'),
                  'distilled_8b': ('teacher_q8_20261208', 'Qwen3-8B', 'finished answers only'),
                  'restyled_8b': ('teacher_q8s_20261209', 'Qwen3-8B with the hesitation words of TaH+ 1.7B', 'finished answers only')}
CAPACITY_RUNS = {'top1': 'capacity_20261210/top1', 'topk': 'capacity_20261210/topk',
                 'n200': 'capacity_20261210/scaling/n200', 'n800': 'capacity_20261210/scaling/n800',
                 'n1600': 'capacity_20261210/scaling/n1600', 'n3595': 'capacity_20261210/scaling/n3595'}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def jdump(value):
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()


class Manifest:
    def __init__(self, data_root):
        self.files, self.data_root = {}, data_root

    def add(self, name, content, purpose, sources):
        target = DATA / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        self.files[name] = dict(bytes=len(content), purpose=purpose, sha256=sha(content),
                                sources=[dict(path=self.show(p), sha256=sha_file(p)) for p in sources])

    def show(self, p):
        p = Path(p)
        return str(p.relative_to(self.data_root)) if p.is_relative_to(self.data_root) else rel(p)


def read_csv(path):
    return list(csv.DictReader(open(path, newline='')))


def wall_seconds(run_dir):
    """Wall time of the finished attempts of a run (an attempt killed before it finished has no finish time)."""
    total = 0.0
    for command in sorted(run_dir.glob('groups/*/runs/*/command.json')):
        c = json.loads(command.read_text())
        if c.get('finished_at'):
            total += (datetime.fromisoformat(c['finished_at']) - datetime.fromisoformat(c['started_at'])).total_seconds()
    return total


def leaf_of(run_dir):
    (leaf,) = glob.glob(str(run_dir / 'canonical' / '*' / '*') + '/')
    return Path(leaf)


# ---------------------------------------------------------------- benchmark runs

def collect(root, manifest):
    rows, runs, sources = [], {}, []
    for variant, (parent, pattern, seeds, threshold, model, cap_override) in VARIANTS.items():
        for bench in BENCH:
            for seed in seeds:
                name = f'{variant}_{bench}_seed{seed}'
                run_dir = root / parent / pattern.format(b=bench, s=seed)
                leaf = leaf_of(run_dir)
                status = json.loads((leaf / 'run_status.json').read_text())
                configs = sorted(run_dir.glob('groups/*/runs/*/eval_config.yaml'))
                cfgs = [yaml.safe_load(c.read_text()) for c in configs]
                cfg = cfgs[-1]
                cap = cap_override or CAP[bench]
                assert all(c['iter_decider_kwargs']['threshold'] == threshold and c['max_new_tokens'] == cap for c in cfgs), name
                assert (cfg['temperature'], cfg['top_p'], cfg['top_k'], cfg['repeat_size'], cfg['dtype']) == (0.6, 0.95, 20, 1, 'bfloat16'), name
                assert status['status'] == 'complete' and status['random_seed'] == seed and status['dataset'] == bench, name
                assert status['completed_samples'] == status['expected_samples'], name
                assert Path(status['model_path']).name == model and status['backend'] == 'tah_engine', (name, status['model_path'])
                detailed = read_csv(leaf / 'detailed_results.csv')
                finish = {}
                for line in open(leaf / 'samples.jsonl'):
                    r = json.loads(line)
                    finish[(r['id'], int(r['sample']))] = r['finish_reason']
                assert len(finish) == len(detailed) == status['expected_samples'], name
                seen = set()
                for r in detailed:
                    key = (r['problem_id'], int(r['sample_idx']))
                    assert key not in seen and key[1] == 0 and finish[key] in ('length', 'eos'), (name, key)
                    seen.add(key)
                    out = int(r['output_tokens'])
                    capped = int(finish[key] == 'length')
                    rows.append([variant, bench, seed, r['problem_id'], int(r['is_correct'] == 'True'), out, capped])
                sources += [leaf / 'detailed_results.csv', leaf / 'samples.jsonl']
                runs[name] = dict(variant=variant, bench=bench, seed=seed, model=model, threshold=threshold,
                                  max_new_tokens=cap, temperature=cfg['temperature'], top_p=cfg['top_p'], top_k=cfg['top_k'],
                                  samples=status['expected_samples'], source=manifest.show(run_dir), wall_seconds=wall_seconds(run_dir),
                                  merged_utc=status['canonical_merge_at'])
    return rows, runs, sources


def samples_xz(rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator='\n')
    w.writerow(['variant', 'bench', 'seed', 'problem_id', 'correct', 'output_tokens', 'capped'])
    w.writerows(rows)
    return lzma.compress(out.getvalue().encode(), preset=9 | lzma.PRESET_EXTREME)


# ---------------------------------------------------------------- telemetry and logs

def metrics_of(run_dir):
    paths = sorted(run_dir.glob('groups/*/runs/*/eval_output/*/**/job_0.metrics.json'))
    assert len(paths) == 1, (run_dir, paths)
    return paths[0], json.loads(paths[0].read_text())['engine_run']


def agreement(root):
    out, sources = {}, []
    for variant, name in {**AGREEMENT, **AGREEMENT_EXTRA}.items():
        path, e = metrics_of(root / R2 / 'ceiling' / 'agreement' / name)
        c = e['ceiling']
        assert c['substitute'] is False and c['strong_sampled_rows'] == 0, name
        out[variant] = dict(second_pass_rows=c['second_pass_rows'], top1_agreement_after_pass2=c['top1_agreement'],
                            top1_agreement_after_pass1=c['top1_agreement_pass1'], fixed=c['fixed'], broken=c['broken'],
                            strong_model=Path(c['strong_model']).name, generated_tokens=e['generated_tokens'],
                            problems=400, seed=42, max_new_tokens=CAP['gsm8k'], source_run=name, wall_seconds=e['wall_seconds'])
        sources.append(path)
    return out, sources


def ceiling_engine(root):
    out, sources = {}, []
    for bench in BENCH:
        path, e = metrics_of(root / R2 / 'ceiling' / f'{bench}_seed42')
        c = e['ceiling']
        out[bench] = dict(restarts=e['restarts'], wasted_tokens=e['wasted_tokens'], generated_tokens=e['generated_tokens'],
                          wall_seconds=e['wall_seconds'], tokens_per_second=e['tokens_per_second'],
                          host_swap_arena_bytes=e['host_swap_arena_bytes'], strong_sampled_rows=c['strong_sampled_rows'],
                          top1_agreement=c['top1_agreement'], strong_model=Path(c['strong_model']).name)
        sources.append(path)
    check = root / R2 / 'ceiling' / 'check.json'
    d = json.loads(check.read_text())
    out['validation'] = {k: d[k] for k in ('positions', 'depth_agree', 'depth_agreement', 'strong_rows', 'strong_match',
                                           'strong_token_is_strong_argmax', 'own_rows', 'own_match', 'own_token_is_own_argmax',
                                           'restarts')}
    out['validation']['sampled_run'] = d['sampled_run']
    sources.append(check)
    return out, sources


def capacity(root):
    out, sources = {}, []
    for key, d in CAPACITY_RUNS.items():
        directory = root / d
        settings = json.loads((directory / 'settings.json').read_text())
        summary = json.loads((directory / 'summary.json').read_text())
        log = [json.loads(line) for line in open(directory / 'log.jsonl')]
        evals = [dict(epoch=e['epoch'], validation=e['validation'], train_set=e.get('train_set'), best=bool(e.get('best')))
                 for e in log if 'validation' in e]
        out[key] = dict(settings={k: settings[k] for k in ('loss', 'train_problems', 'validation_problems', 'epochs', 'lr', 'seed',
                                                           'positions_per_step')},
                        best_validation=summary['best_validation'], evaluations=evals, training_seconds=summary['seconds'])
        sources += [directory / 'settings.json', directory / 'summary.json', directory / 'log.jsonl']
    return out, sources


def distillation(root):
    out, sources = {}, []
    for variant, (d, teacher, data) in ADAPTER_ROUNDS.items():
        directory = root / d / 'train'
        summary = json.loads((directory / 'summary.json').read_text())
        log = [json.loads(line) for line in open(directory / 'log.jsonl')]
        evals = [dict(epoch=e['epoch'], validation=e['validation'], best=bool(e.get('best'))) for e in log if 'validation' in e]
        out[variant] = dict(teacher=teacher, training_data=data, best_validation=summary['best_validation'], evaluations=evals,
                            training_seconds=summary['seconds'])
        sources += [directory / 'summary.json', directory / 'log.jsonl']
    return out, sources


def rl_training(root):
    directory = root / 'rl_router_20261207' / 'train'
    settings = json.loads((directory / 'settings.json').read_text())
    keep = ('steps', 'problems', 'group', 'max_new_tokens', 'tau', 'beta', 'lr', 'batch_size', 'memory_fraction', 'seed',
            'threshold', 'pool_size')
    log = [json.loads(line) for line in open(directory / 'log.jsonl')]
    steps = [{k: e[k] for k in ('step', 'accuracy', 'truncated', 'mean_tokens', 'groups_used', 'rollouts_used',
                                'generate_seconds', 'seconds', 'two_pass_share', 'kl')} for e in log]
    collection = root / 'onpolicy_r1_20261206' / 'progress.json'
    c = json.loads(collection.read_text())
    return (dict(settings={k: settings[k] for k in keep}, steps=steps, device_note='NVIDIA GeForce RTX 3090, 24 GB',
                 onpolicy_collection={k: c[k] for k in ('device', 'completed_problems', 'tokens_this_run', 'seconds_this_run',
                                                        'tokens_per_second', 'batch_size')}),
            [directory / 'settings.json', directory / 'log.jsonl', collection])


def git_commit():
    return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, default=Path('/mnt/windows/TaH-data'))
    args = p.parse_args()
    root = args.data_root
    manifest = Manifest(root)
    rows, runs, sources = collect(root, manifest)
    manifest.add('samples.csv.xz', samples_xz(rows),
                 'One row per answer: variant (original, router, distilled_1p7b, distilled_8b, restyled_8b, onpolicy, rl, '
                 'ceiling, and the 16,384-token runs original_16k, router_16k, distilled_8b_16k), bench, seed, problem_id, '
                 'correct (0/1), output_tokens, capped (1 if generation stopped at the token limit).', sources)
    manifest.add('runs.json', jdump(dict(runs=runs, caps=CAP, note='model paths are directory names below models/')),
                 'Per-run settings: threshold, token cap, sampling settings, wall time, source directory.', [])
    a, a_src = agreement(root)
    manifest.add('agreement.json', jdump(a), 'Observe-mode counters (engine_run.ceiling of job_0.metrics.json) of the agreement '
                 'runs: first 400 GSM8K problems, seed 42.', a_src)
    c, c_src = ceiling_engine(root)
    manifest.add('ceiling_engine.json', jdump(c), 'Cost (restarts, wasted tokens, wall time) and agreement of the ceiling runs, '
                 'and the validation check of the ceiling engine.', c_src)
    cap, cap_src = capacity(root)
    manifest.add('capacity.json', jdump(cap), 'Capacity test (200 problems, 30 epochs) and data-scaling runs of the second-pass '
                 'adapter: validation and training-set agreement per evaluation.', cap_src)
    d, d_src = distillation(root)
    manifest.add('distillation_offline.json', jdump(d), 'Offline validation metrics of the three distilled adapters.', d_src)
    import hesitation_mass
    manifest.add('mechanism/hesitation_mass.json', jdump(hesitation_mass.compute(root)),
                 'Probability mass the teachers put on twelve hesitation tokens (scripts/hesitation_mass.py).',
                 [root / 'lora_finished_20261208' / 'data.pt'] +
                 [root / 'onpolicy_r1_20261206' / t / 'teacher.json' for _, t in hesitation_mass.TEACHERS])
    r, r_src = rl_training(root)
    manifest.add('rl_training.json', jdump(r), 'Sequence-level RL settings and per-step log; collection counters of the '
                 'on-policy round.', r_src)
    manifest.add('paper.json', jdump(dict(
        source='https://arxiv.org/html/2511.08577v4', table=7, caption='Performance of 1.7B models under restricted inference depth',
        note=('Rows are TaH+ 1.7B trained with maximum depth 2 and run at inference depth 2 or restricted to depth 1; '
              'average over the three task categories (math, science, code), in percent.'),
        standard_depth1=47.5, tah_plus_depth2=53.7, tah_plus_depth1_at_inference=50.6)),
        'Published numbers of Table 7 (typed from the paper).', [])
    checkpoints = {}
    for m in sorted({v[4] for v in VARIANTS.values()}):
        for f in ('iter_decider.bin', 'model.safetensors'):
            if (REPO / 'models' / m / f).exists():
                checkpoints[f'models/{m}/{f}'] = sha_file(REPO / 'models' / m / f)
    env = {}
    for k in ('torch', 'transformers', 'numpy', 'PyYAML', 'flashinfer-python'):
        try:
            env[k] = importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:
            pass
    env['python'] = platform.python_version()
    (DATA / 'MANIFEST.json').write_bytes(jdump(dict(
        archive_git_commit=git_commit(), archived_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        working_tree_note='The code of this chapter (ceiling engine, redecide.py, lora_fast.py, teacher_restyle.py, '
                          'alternating-round scripts) was uncommitted at curation; it is committed with this data.',
        checkpoint_sha256=checkpoints, environment=env, seeds=sorted({s for v in VARIANTS.values() for s in v[2]}),
        run_dates_utc=dict(first=min(r['merged_utc'] for r in runs.values()), last=max(r['merged_utc'] for r in runs.values())),
        files=manifest.files)))
    total = sum(f['bytes'] for f in manifest.files.values())
    print(f'Wrote {len(manifest.files)} data files ({total / 1e6:.2f} MB) and MANIFEST.json; {len(rows)} sample rows.')


if __name__ == '__main__':
    main()
