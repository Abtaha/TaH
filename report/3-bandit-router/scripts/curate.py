#!/usr/bin/env python3
"""CPU-only curation of chapter 3 (bandit router) into data/.

Reads the final outputs named below (all stay outside the repository) and writes the compact
tables that analyze.py needs, plus MANIFEST.json (source paths and SHA256 of every input,
checkpoint hashes, environment, git commit, seeds, dates).

    .venv-tah/bin/python report/3-bandit-router/scripts/curate.py [--data-root /mnt/windows/TaH-data]

Outputs under data/:
  benchmarks/samples.csv.xz   one row per generated answer (decider and router, three seeds, 11 groups)
  benchmarks/runs.json        per-run settings (threshold, model, config hashes, dates, attempts)
  benchmarks/samples_r3.csv.xz  R3: one row per GSM8K answer of seeds 101-109 (decider and router), same columns
  benchmarks/runs_r3.json     their per-run settings
  benchmarks/paper.json       published TaH+ 0.6B scores (Table 2)
  threshold/authors.json      the authors' published 0.6B eval configs and their MATH500 run
  calibration/matched_rate.json  the two bisections of the router threshold (decider threshold 0.85 and 0.9)
  offline/test.json           entries of the held-out evaluation used in the chapter
  export/export.json          export report of the router checkpoint; export/parity.json engine parity check
  fixed_depth/samples.csv.xz  one row per answer of the fixed-depth baselines (always-1 on GSM8K and MATH500, always-2 on MATH500, seed 42)
  fixed_depth/runs.json       their per-run settings
  offline/second_pass.json    when a second pass helps (second_pass_analysis.py on the held-out set)
  offline/entropy_overlap.json  overlap of router and entropy picks by budget (entropy_overlap.py, held-out set)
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

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = ROOT / 'data'
SEEDS = (42, 1234, 2024)
R3_SEEDS = tuple(range(101, 110))   # R3 (PROTOCOL.md): nine more GSM8K seeds, both policies
WHO = ('base', 'router')
# protocol file name -> (dataset key of the eval harness, is code)
GROUPS = {'gsm8k': 'gsm8k', 'math500': 'math500', 'amc23': 'amc23', 'olympiadbench': 'olympiadbench',
          'aime25': 'aime25', 'gpqa': 'gpqa', 'mmlu_stem': 'mmlu_stem',
          'tah2_humaneval_plus': 'humaneval', 'tah2_mbpp_plus': 'mbpp',
          'humaneval_plus': 'humaneval', 'mbpp_plus': 'mbpp'}
CODE = ('humaneval', 'mbpp')
PAPER_NAMES = dict(gsm8k='gsm8k', math500='math500', amc23='amc23', olympiadbench='olympiadbench', aime25='aime25',
                   gpqa='gpqa', mmlu_stem='mmlu_stem', humaneval='humaneval', mbpp='mbpp')
PROTOCOLS = 'research/bandit_router/eval/paper085/protocols'
BASE_MODEL = 'models/TaH-plus-0.6B'
ROUTER_MODEL = 'models/TaH-plus-0.6B-bandit-v2'
FIXED_PROTOCOLS = 'research/bandit_router/eval/fixed_depth/protocols'
FIXED_JOBS = [('always1', 'gsm8k', 42), ('always1', 'math500', 42), ('always2', 'math500', 42)]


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
    def __init__(self):
        self.files = {}

    def add(self, name, content, purpose, sources):
        target = DATA / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        self.files[name] = dict(bytes=len(content), purpose=purpose, sha256=sha(content),
                                sources=[dict(path=rel(p), sha256=sha_file(p)) for p in sources])


# ---------------------------------------------------------------- benchmark runs

def leaf_of(run_dir):
    (leaf,) = glob.glob(str(run_dir / 'canonical' / '*' / '*') + '/')
    tasks = glob.glob(leaf + 'TASK_*/')   # a run restricted to a problem range has one TASK_<start>_<end> level
    if tasks:
        (leaf,) = tasks
    return Path(leaf)


def read_csv(path):
    return list(csv.DictReader(open(path, newline='')))


def run_record(run_dir, who, group, seed, leaf, protocols=PROTOCOLS):
    """Settings and timing of one merged run: threshold, config hashes, dates, attempts."""
    status = json.loads((leaf / 'run_status.json').read_text())
    state = json.loads((run_dir / 'protocol_state.json').read_text())
    attempts = []
    for command in sorted(run_dir.glob('groups/*/runs/*/command.json')):
        c = json.loads(command.read_text())
        attempts.append(dict(attempt=command.parent.name, started_utc=c['started_at'],
                             finished_utc=c.get('finished_at'), status=c.get('status')))
    eval_config = yaml.safe_load(next(run_dir.glob('groups/*/runs/*/eval_config.yaml')).read_text())
    protocol = yaml.safe_load((REPO / protocols / who / f'{group}.yaml').read_text())
    spec = protocol['groups'][0]
    assert spec['datasets'] == [GROUPS[group]] and status['status'] == 'complete' and status['random_seed'] == seed
    assert status['completed_samples'] == status['expected_samples']
    # An attempt killed before finishing (e.g. a GPU hang before its first answer) has no finish time and
    # contributes no answers; wall time counts finished attempts.
    seconds = sum((datetime.fromisoformat(a['finished_utc']) - datetime.fromisoformat(a['started_utc'])).total_seconds()
                  for a in attempts if a['finished_utc'])
    return dict(who=who, group=group, seed=seed, dataset=GROUPS[group], protocol=status['protocol'],
                model=rel(status['model_path']), backend=status['backend'],
                threshold=eval_config['iter_decider_kwargs']['threshold'], dtype=eval_config['dtype'],
                temperature=eval_config['temperature'], top_p=eval_config['top_p'], top_k=eval_config['top_k'],
                max_new_tokens=eval_config['max_new_tokens'], repeat_size=eval_config['repeat_size'],
                code_prompt=eval_config.get('code_prompt', 'harness'),
                expected_samples=status['expected_samples'], completed_samples=status['completed_samples'],
                protocol_config=rel(status['protocol_source']), protocol_config_sha256=status['protocol_config_sha256'],
                eval_config_sha256=status['eval_config_sha256'], created_utc=state['created_at'],
                merged_utc=status['canonical_merge_at'], attempts=attempts, wall_seconds=seconds)


def collect_runs(root, manifest, jobs=None, protocols=PROTOCOLS):
    """Per-sample rows of all runs; correctness of code answers = base and plus EvalPlus tests pass."""
    rows, runs, sources = [], {}, []
    jobs = jobs or [(w, g, s) for w in WHO for g in GROUPS for s in SEEDS]
    for who, group, seed in jobs:
        dataset = GROUPS[group]
        run_dir = root / f'{who}_{group}_seed{seed}'
        leaf = leaf_of(run_dir)
        name = f'{who}_{group}_seed{seed}'
        record = run_record(run_dir, who, group, seed, leaf, protocols)
        detailed = read_csv(leaf / 'detailed_results.csv')
        stats = {r['problem_id']: r for r in read_csv(leaf / 'evaluation_stats.csv')
                 if r['problem_id'] and not r['problem_id'].startswith('Total')}
        sources.append(leaf / 'detailed_results.csv')
        sources.append(leaf / 'evaluation_stats.csv')
        code = None
        if dataset in CODE:
            code_path = leaf / 'code_solutions.eval_results.json'
            sources.append(code_path)
            evaluation = json.loads(code_path.read_text())
            code = evaluation.get('eval', evaluation)
        finish = {}
        sources.append(leaf / 'samples.jsonl')
        for line in open(leaf / 'samples.jsonl'):
            rec = json.loads(line)
            finish[(rec['id'], int(rec['sample']))] = rec['finish_reason']
        assert len(finish) == len(detailed), name
        seen, missing_solution = set(), 0
        per_problem = {}
        for r in detailed:
            key = (r['problem_id'], int(r['sample_idx']))
            assert key not in seen, f'duplicate {name} {key}'
            seen.add(key)
            if dataset in CODE:
                task = r['problem_id'].split('_', 1)[1]
                solutions = code.get(task, [])
                if int(r['sample_idx']) < len(solutions):
                    s = solutions[int(r['sample_idx'])]
                    correct = s.get('base_status') == 'pass' and s.get('plus_status') == 'pass'
                else:
                    correct, missing_solution = False, missing_solution + 1
            else:
                correct = r['is_correct'] == 'True'
            n = int(r['pass_stat_tokens'])
            two = round(float(r['fraction_tokens_at_least_2_passes']) * n)
            assert abs(two - float(r['fraction_tokens_at_least_2_passes']) * n) < 0.01
            out = int(r['output_tokens'])
            capped = int(finish[key] == 'length')
            assert finish[key] in ('length', 'eos'), (name, key, finish[key])
            rows.append([who, seed, group, r['problem_id'], int(r['sample_idx']), int(correct), out, n, two,
                         capped])
            p = per_problem.setdefault(r['problem_id'], [0, 0, 0])
            p[0] += int(correct)
            p[1] += 1
            p[2] += n
        # Cross-checks against the harness's per-problem table (non-code correctness, token counts).
        assert set(stats) == set(per_problem), name
        for pid, (c, count, tokens) in per_problem.items():
            s = stats[pid]
            assert count == int(float(s['total_samples'])) and tokens == int(float(s['pass_stat_tokens'])), (name, pid)
            if dataset not in CODE:
                assert c == int(float(s['correct_count'])), (name, pid)
        record['problems'] = len(per_problem)
        record['samples'] = len(detailed)
        record['code_without_graded_solution'] = missing_solution
        runs[name] = record
    return rows, runs, sources


def samples_xz(rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator='\n')
    w.writerow(['who', 'seed', 'group', 'problem_id', 'sample', 'correct', 'output_tokens', 'pass_tokens',
                'two_pass_tokens', 'capped'])
    w.writerows(rows)
    return lzma.compress(out.getvalue().encode(), preset=9 | lzma.PRESET_EXTREME)


# ---------------------------------------------------------------- threshold evidence (authors' configs)

def authors(manifest):
    """Authors' published 0.6B eval configs (thresholds) and their MATH500 run, regraded with our grader."""
    base = REPO / BASE_MODEL / 'eval_results'
    sources, thresholds = [], {}
    for d in sorted(base.glob('*_tah')):
        (leaf,) = [p for p in d.iterdir() if p.is_dir()]
        (cfg,) = leaf.glob('*.yaml')
        c = yaml.safe_load(cfg.read_text())
        thresholds[d.name[:-4]] = dict(threshold=c['iter_decider_kwargs']['threshold'],
                                       max_new_tokens=c['max_new_tokens'], repeat_size=c['repeat_size'],
                                       config=rel(cfg))
        sources.append(cfg)
    (leaf,) = [p for p in (base / 'math500_tah').iterdir() if p.is_dir()]
    stats = [r for r in read_csv(leaf / 'evaluation_stats.csv') if r['problem_id'].startswith('math500_')]
    dist = {int(r['iter_count']): int(r['token_count'])
            for r in read_csv(leaf / 'iter_count_distribution.csv') if r['iter_count'].isdigit()}
    cap = thresholds['math500']['max_new_tokens']
    sys.path.insert(0, str(REPO))
    from tah.evaluate import matheval
    graded = theirs = n = 0
    for line in open(leaf / 'samples.jsonl'):
        r = json.loads(line)
        graded += bool(matheval.evaluator_map['math500'].rule_judge(r['output'], r['correct_answer'])[0])
        theirs += str(r['is_correct']) == 'True'
        n += 1
    paper = json.loads((REPO / 'research/paper_baselines/published_0.6b.json').read_text())
    record = dict(
        thresholds=thresholds,
        math500=dict(problems=len(stats), correct_by_authors=int(sum(float(r['correct_count']) for r in stats)),
                     correct_regraded_with_our_grader=graded, correct_by_authors_per_sample_flag=theirs, samples=n,
                     answers_at_cap=sum(float(r['avg_output_length']) >= cap for r in stats), cap=cap,
                     tokens=sum(dist.values()), two_pass_tokens=dist.get(2, 0), single_pass_tokens=dist.get(1, 0),
                     source_run=rel(leaf)))
    sources += [leaf / 'evaluation_stats.csv', leaf / 'iter_count_distribution.csv', leaf / 'samples.jsonl']
    return record, sources, paper


# ---------------------------------------------------------------- calibration, offline result, export

def calibration(root):
    out, sources = {}, []
    for key, name in (('thr085', 'calibration085'), ('thr090', 'calibration')):
        path = root / 'r2_06b' / name / 'threshold.json'
        d = json.loads(path.read_text())
        ids = d.pop('problem_ids')
        s = d['settings']
        d['settings'] = {k: s[k] for k in ('base_config', 'router_config', 'problems', 'max_new_tokens', 'batch_size',
                                           'steps', 'low', 'high', 'seed')}
        d['questions'] = dict(count=len(ids), sha256_of_ids=sha('\n'.join(ids).encode()))
        out[key] = d
        sources.append(path)
    return out, sources


def offline(root):
    path = root / 'math10k_v2_20261203' / 'evaluation' / 'test.json'
    d = json.loads(path.read_text())
    selected = 'decider_warm_teacher_logistic/lambda_0.2'
    budgets = ['imitation_budget', '0.05', '0.1', '0.2']
    comparisons = {k: d['comparisons'][k] for k in (
        f'primary:{selected}_vs_imitation_matched',
        f'{selected}_vs_entropy_matched',
        'primary:all_teacher_logistic/lambda_0.2_vs_imitation_matched',
        'secondary:all_teacher/lambda_0.2_vs_imitation_matched')}
    matched = {b: {k: d['matched'][b][k] for k in ('budget', 'oracle_reference', 'oracle_teacher', 'entropy', selected)}
               for b in budgets}
    train = json.loads((root / 'math10k_v2_20261203' / 'train' / 'decider_warm_teacher_logistic' / 'summary.json')
                       .read_text())
    packed = json.loads((root / 'math10k_v2_20261203' / 'packed' / 'packed.json').read_text())
    summary = dict(
        split_problems={k: len(v['problems']) for k, v in packed['parts'].items()},
        test=dict(problems=d['problems'], rows=d['rows'], tokens=d['tokens'],
                  imitation_continue_fraction=d['imitation_continue_fraction'], selected=selected),
        baselines={k: d['baselines'][k] for k in ('always_1', 'always_2', 'imitation', 'oracle_reference_unconstrained',
                                                  'oracle_teacher_unconstrained')},
        matched=matched, comparisons=comparisons,
        training=dict(parameters=train['router']['parameters'], objective=train['objective'], reward=train['reward'],
                      init=train['init'], train_rows=train['train_rows'], validation_rows=train['validation_rows'],
                      selected_penalty=train['selected_penalty'], selected_epoch=train['selected_epoch'],
                      seconds=train['seconds'], validation_imitation=train['matched_validation']['imitation'],
                      validation_router=train['matched_validation']['bandit']))
    return summary, [path, path.parent.parent / 'train' / 'decider_warm_teacher_logistic' / 'summary.json',
                     root / 'math10k_v2_20261203' / 'packed' / 'packed.json']


def export_record():
    path = REPO / ROUTER_MODEL / 'export.json'
    d = json.loads(path.read_text())
    keep = ('threshold', 'threshold_dtype', 'imitation_continue_fraction_validation', 'validation',
            'validation_imitation', 'bf16_vs_float32', 'held_out', 'held_out_imitation')
    return {k: d[k] for k in keep}, [path]


def runtimes(off):
    """Logged durations of the GPU/CPU stages that are not in the benchmark runs (hours unless named)."""
    return dict(
        note=('Durations read from the logs of the original run (RESULTS.md of math10k_v2_20261203, run_v2.log, '
              'calibrate.log); one RTX 3090. Recorded by hand; the benchmark durations are computed from runs.json.'),
        teacher_pass_hours=2.1, collection_hours=10.1, pack_minutes=9,
        training_decider_warm_minutes=off['training']['seconds'] / 60, training_sweep_hours=6.4,
        held_out_evaluation_minutes=5, calibration_minutes=50)


# ---------------------------------------------------------------- main

def git_commit():
    return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, default=Path('/mnt/windows/TaH-data'))
    args = p.parse_args()
    root = args.data_root
    manifest = Manifest()

    rows, runs, sources = collect_runs(root / 'r2_06b' / 'thr085', manifest)
    manifest.add('benchmarks/samples.csv.xz', samples_xz(rows),
                 'One row per answer: who (base = checkpoint decider, router), seed, group, problem_id, sample, '
                 'correct (0/1), output_tokens, pass_tokens (generated tokens with pass statistics), '
                 'two_pass_tokens (of those, tokens that took a second pass), capped (1 if generation stopped at the '
                 'token limit, finish reason length).', sources)
    manifest.add('benchmarks/runs.json', jdump(dict(
        seeds=list(SEEDS), runs=runs, repo_root_note='model and config paths are relative to the repository root')),
        'Per-run settings, config hashes, dates and wall time.',
        [root / 'r2_06b' / 'thr085' / f'{w}_{g}_seed{s}' / 'protocol_state.json'
         for w in WHO for g in GROUPS for s in SEEDS])
    r3_jobs = [(w, 'gsm8k', s) for w in WHO for s in R3_SEEDS]
    r3_rows, r3_runs, r3_sources = collect_runs(root / 'r2_06b' / 'thr085', manifest, r3_jobs)
    manifest.add('benchmarks/samples_r3.csv.xz', samples_xz(r3_rows),
                 'R3 (report/PROTOCOL.md): one row per GSM8K answer of seeds 101-109, decider and router, same columns as '
                 'benchmarks/samples.csv.xz.', r3_sources)
    manifest.add('benchmarks/runs_r3.json', jdump(dict(
        seeds=list(R3_SEEDS), runs=r3_runs, repo_root_note='model and config paths are relative to the repository root')),
        'Per-run settings, config hashes, dates and wall time of the R3 runs.',
        [root / 'r2_06b' / 'thr085' / f'{w}_{g}_seed{s}' / 'protocol_state.json' for w, g, s in r3_jobs])
    authors_record, a_sources, paper = authors(manifest)
    manifest.add('threshold/authors.json', jdump(authors_record),
                 "Decider thresholds of the authors' published TaH+ 0.6B eval configs and their MATH500 run "
                 '(two-pass tokens, answers at the cap, accuracy by their grader and regraded with ours).', a_sources)
    manifest.add('benchmarks/paper.json', jdump(dict(source=paper['source'], table=paper['table'], row='TaH+',
                                                     scores=paper['TaH+'])),
                 'Published TaH+ 0.6B pass@1 (percent), Table 2 of the paper.',
                 [REPO / 'research/paper_baselines/published_0.6b.json'])
    cal, c_sources = calibration(root)
    manifest.add('calibration/matched_rate.json', jdump(cal),
                 'Bisection of the router threshold on 256 held-out validation questions generated by both '
                 'checkpoints: decider rate, every threshold tried, chosen threshold (decider threshold 0.85 and 0.9).',
                 c_sources)
    off, o_sources = offline(root)
    manifest.add('offline/test.json', jdump(off),
                 'Held-out next-token evaluation (1,000 problems): baselines, matched-budget rows and the '
                 'comparisons used in the chapter, and the selected training run.', o_sources)
    fixed_root = root / 'r2_06b' / 'fixed_depth'
    f_rows, f_runs, f_sources = collect_runs(fixed_root, manifest, FIXED_JOBS, FIXED_PROTOCOLS)
    manifest.add('fixed_depth/samples.csv.xz', samples_xz(f_rows),
                 'Fixed-depth baselines of the TaH+ 0.6B checkpoint, one row per answer, same columns as '
                 'benchmarks/samples.csv.xz; who: always1 (decider threshold 1.0, never a second pass) or always2 '
                 '(threshold -1.0, a second pass on every token).', f_sources)
    manifest.add('fixed_depth/runs.json', jdump(dict(
        seeds=[42], runs=f_runs, repo_root_note='model and config paths are relative to the repository root')),
        'Per-run settings, config hashes, dates and wall time of the fixed-depth runs.',
        [fixed_root / f'{w}_{g}_seed{s}' / 'protocol_state.json' for w, g, s in FIXED_JOBS])
    sp_path = root / 'math10k_v2_20261203' / 'second_pass' / 'second_pass.json'
    manifest.add('offline/second_pass.json', jdump(json.loads(sp_path.read_text())),
                 'Per-token effect of a second pass on the held-out set (research/bandit_router/second_pass_analysis.py): '
                 'every token, the decider\'s choices, entropy deciles, and the decider, router, entropy rule and '
                 'teacher oracle on the sampled rows at the decider\'s share.', [sp_path])
    eo_path = root / 'math10k_v2_20261203' / 'second_pass' / 'entropy_overlap.json'
    manifest.add('offline/entropy_overlap.json', jdump(json.loads(eo_path.read_text())),
                 'Overlap of the router\'s and the entropy rule\'s second-pass picks at equal shares, with the loss of '
                 'each rule and the gain on the tokens only one rule picks (research/bandit_router/entropy_overlap.py, '
                 'held-out sampled rows; the first share is the decider\'s).', [eo_path])
    export, e_sources = export_record()
    manifest.add('runtimes.json', jdump(runtimes(off)), 'Logged durations of the training-side stages.',
                 [REPO / 'research/bandit_router/math10k_v2_20261203/RESULTS.md'])
    manifest.add('export/export.json', jdump(export), 'Export report of the router checkpoint '
                 '(bfloat16 threshold, rates, float32 vs bfloat16 agreement).', e_sources)
    parity_path = root / 'math10k_v2_20261203/parity/parity.json'
    parity = json.loads(parity_path.read_text())
    parity = {k: parity[k] for k in ('problems', 'tokens', 'threshold', 'engine_continue_fraction',
                                     'disagreement_vs_float32_percent', 'disagreement_vs_bf16_replica_percent',
                                     'engine_decision_matches_own_logit')}
    manifest.add('export/parity.json', jdump(parity), 'Engine parity of the exported checkpoint '
                 '(research/bandit_router/parity_engine.py compare on 16 held-out problems).', [parity_path])

    checkpoints = {f'{d}/{f}': sha_file(REPO / d / f) for d, f in (
        (BASE_MODEL, 'model.safetensors'), (BASE_MODEL, 'iter_decider.bin'), (ROUTER_MODEL, 'iter_decider.bin'))}
    env = {}
    for k in ('torch', 'transformers', 'numpy', 'PyYAML', 'flashinfer-python', 'evalplus'):
        try:
            env[k] = importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:
            pass
    env['python'] = platform.python_version()
    (DATA / 'MANIFEST.json').write_bytes(jdump(dict(
        archive_git_commit=git_commit(), archived_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        working_tree_note='Code of this chapter added after the commit above (fixed-depth configs, '
                          'second_pass_analysis.py, entropy_overlap.py) was uncommitted at curation; it is committed with this data.',
        checkpoint_sha256=checkpoints, environment=env, seeds=list(SEEDS), r3_seeds=list(R3_SEEDS),
        benchmark_dates_utc=dict(first_run_created=min(r['created_utc'] for r in runs.values()),
                                 last_run_merged=max(r['merged_utc'] for r in runs.values())),
        files=manifest.files)))
    total = sum(f['bytes'] for f in manifest.files.values())
    print(f'Wrote {len(manifest.files)} data files ({total / 1e6:.2f} MB) and MANIFEST.json; {len(rows)} sample rows.')


if __name__ == '__main__':
    main()
