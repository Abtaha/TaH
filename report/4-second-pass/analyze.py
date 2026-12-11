#!/usr/bin/env python3
"""Deterministic CPU analysis of chapter 4 (second pass of TaH+ 0.6B). Reads only data/; standard library.

Writes README.md (from README.template.md) and tables/*.tex (booktabs) and tables/analysis.json. A second run is
byte-identical. Run `python3 report/4-second-pass/analyze.py` from any working directory (Python 3.10; the bootstrap
uses the standard library's random generator, whose stream is fixed within a minor version).
"""
import csv
import hashlib
import io
import json
import lzma
import math
import random
import re
import sys
from itertools import repeat
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
TABLES = ROOT / 'tables'
SEEDS = (42, 1234, 2024)
BOOTSTRAP = 10000          # problem-level resamples
BOOTSTRAP_SEED = 0
BENCH = (('gsm8k', 'GSM8K'), ('math500', 'MATH500'))
CAP = {'gsm8k': 4096, 'math500': 8192}
NAME = {'original': 'Original', 'router': 'Router', 'distilled_1p7b': 'Distilled from TaH+ 1.7B',
        'distilled_8b': 'Distilled from Qwen3-8B', 'restyled_8b': 'Restyled 8B teacher', 'onpolicy': 'On-policy round',
        'rl': 'Sequence-level RL', 'ceiling': 'Ceiling'}


# ---------------------------------------------------------------- input and integrity

def raw(name):
    return (DATA / name).read_bytes()


def read(name):
    return json.loads(raw(name))


def verify():
    manifest = read('MANIFEST.json')
    actual = {str(p.relative_to(DATA)) for p in DATA.rglob('*') if p.is_file()}
    expected = set(manifest['files']) | {'MANIFEST.json'}
    if actual != expected:
        raise ValueError(f'Unmanifested or missing data files: {actual ^ expected}')
    for name, item in manifest['files'].items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('SHA256 mismatch: ' + name)
    return manifest


def load_samples():
    """(variant, bench, seed) -> {problem_id: (correct, output_tokens, capped)}"""
    runs = {}
    for r in csv.DictReader(io.StringIO(lzma.decompress(raw('samples.csv.xz')).decode())):
        run = runs.setdefault((r['variant'], r['bench'], int(r['seed'])), {})
        assert r['problem_id'] not in run
        run[r['problem_id']] = (int(r['correct']), int(r['output_tokens']), int(r['capped']))
    return runs


def check_runs(runs_meta, samples):
    for name, r in runs_meta['runs'].items():
        assert (r['temperature'], r['top_p'], r['top_k']) == (0.6, 0.95, 20), name
        data = samples[(r['variant'], r['bench'], r['seed'])]
        assert len(data) == r['samples'], name
        expected_cap = 16384 if r['variant'].endswith('_16k') else CAP[r['bench']]
        assert r['max_new_tokens'] == expected_cap, name
    for bench, n in (('gsm8k', 1319), ('math500', 500)):     # every variant answers the same problems
        ids = {frozenset(v) for (variant, b, s), v in samples.items() if b == bench}
        assert len(ids) == 1 and len(next(iter(ids))) == n, bench


# ---------------------------------------------------------------- statistics

def bootstrap_interval(diff):
    """Percentile 95% interval of the mean difference over problem resamples (10,000, fixed seed)."""
    n = len(diff)
    pick = random.Random(BOOTSTRAP_SEED)._randbelow
    get = diff.__getitem__
    means = sorted(sum(map(get, map(pick, repeat(n, n)))) / n for _ in range(BOOTSTRAP))
    return means[int(0.025 * BOOTSTRAP)], means[int(0.975 * BOOTSTRAP)]


def per_problem(samples, variant, bench, seeds, field):
    """problem_id -> mean over the seeds of the field (0 correct, 2 capped)."""
    total = {}
    for seed in seeds:
        for pid, row in samples[(variant, bench, seed)].items():
            total[pid] = total.get(pid, 0) + row[field]
    return {pid: v / len(seeds) for pid, v in total.items()}


def seeds_of(*variants_meta):
    return SEEDS


def level(samples, variant, bench, seeds, field=0):
    values = per_problem(samples, variant, bench, seeds, field)
    return sum(values.values()) / len(values)


def finished_accuracy(samples, variant, bench, seeds=SEEDS):
    """Accuracy among the answers that were not cut at the token limit (pooled over seeds)."""
    rows = [r for s in seeds for r in samples[(variant, bench, s)].values() if not r[2]]
    return sum(r[0] for r in rows) / len(rows)


def difference(samples, a, b, bench, seeds, field=0):
    """b minus a: mean over problems of the per-problem difference, with its paired bootstrap interval."""
    x, y = per_problem(samples, a, bench, seeds, field), per_problem(samples, b, bench, seeds, field)
    assert set(x) == set(y)
    diff = [y[i] - x[i] for i in sorted(x)]
    lo, hi = bootstrap_interval(diff)
    return dict(diff=sum(diff) / len(diff), ci=[lo, hi], a=sum(x.values()) / len(x), b=sum(y.values()) / len(y),
                problems=len(diff), seeds=list(seeds))


# ---------------------------------------------------------------- formatting

def pp(x, digits=1, sign=False):
    text = f'{100 * x:.{digits}f}'
    if text.lstrip('-').strip('0.') == '':
        text = text.lstrip('-')
    if sign and not text.startswith('-'):
        text = '+' + text
    return text


def ci_text(d, digits=1):
    return f"{pp(d['diff'], digits, True)} [{pp(d['ci'][0], digits, True)}, {pp(d['ci'][1], digits, True)}]"


def esc(s):
    return ''.join({'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '_': r'\_', '#': r'\#', '$': r'\$',
                    '{': r'\{', '}': r'\}', '→': r'$\to$', '−': '-', '`': ''}.get(c, c) for c in str(s))


def table(name, headers, body, align=None):
    body = [[str(c) for c in row] for row in body]
    tex = ['% Generated by analyze.py; requires booktabs.', r'\begin{tabular}{' + (align or 'l' * len(headers)) + '}',
           r'\toprule', ' & '.join(map(esc, headers)) + r' \\', r'\midrule']
    tex += [r'\midrule' if row[0] == '' else ' & '.join(map(esc, row)) + r' \\' for row in body]
    tex += [r'\bottomrule', r'\end{tabular}', '']
    (TABLES / (name + '.tex')).write_text('\n'.join(tex))
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(row) + ' |' for row in body if row[0] != ''])


# ---------------------------------------------------------------- 1. ceiling

def ceiling_section(values, analysis, samples):
    engine = read('ceiling_engine.json')
    rows, out = [], {}
    for bench, label in BENCH:
        s = (42,)
        vs_orig = difference(samples, 'original', 'ceiling', bench, s)
        vs_router = difference(samples, 'router', 'ceiling', bench, s)
        cap_orig = difference(samples, 'original', 'ceiling', bench, s, 2)
        out[bench] = dict(vs_original=vs_orig, vs_router=vs_router, capped_vs_original=cap_orig, router=level(samples, 'router', bench, s))
        rows.append([label, pp(vs_orig['a']), pp(out[bench]['router']), pp(vs_orig['b']), ci_text(vs_orig),
                     ci_text(vs_router), f"{pp(cap_orig['a'])} / {pp(cap_orig['b'])}"])
        e = engine[bench]
        out[bench]['engine'] = e
        k = bench[0]
        values.update({f'ce_{k}_orig': pp(vs_orig['a']), f'ce_{k}_ceil': pp(vs_orig['b']), f'ce_{k}_diff': pp(vs_orig['diff'], 1, True),
                       f'ce_{k}_ci': f"[{pp(vs_orig['ci'][0], 1, True)}, {pp(vs_orig['ci'][1], 1, True)}]",
                       f'ce_{k}_rdiff': pp(vs_router['diff'], 1, True),
                       f'ce_{k}_wasted': f"{100 * e['wasted_tokens'] / (e['wasted_tokens'] + e['generated_tokens']):.0f}",
                       f'ce_{k}_restarts': f"{e['restarts']:,}", f'ce_{k}_hours': f"{e['wall_seconds'] / 3600:.1f}",
                       f'ce_{k}_agree': f"{100 * e['top1_agreement']:.0f}", f'ce_{k}_rows': f"{e['strong_sampled_rows']:,}"})
    headers = ['Benchmark', 'Original (%)', 'Router (%)', 'Ceiling (%)', 'Ceiling minus original (pp) [95% CI]',
               'Ceiling minus router (pp) [95% CI]', 'Answers cut at the cap: original / ceiling (%)']
    values['ceiling_table'] = table('ceiling', headers, rows, 'lrrrrrr')
    v = engine['validation']
    values.update(ce_check_positions=f"{v['positions']:,}", ce_check_depth=f"{100 * v['depth_agreement']:.1f}",
                  ce_check_strong=f"{100 * v['strong_token_is_strong_argmax']:.1f}")
    analysis['ceiling'] = out


# ---------------------------------------------------------------- 2. agreement

def agreement_section(values, analysis):
    d = read('agreement.json')
    labels = (('original', 'Original'), ('router', 'Router'), ('distilled_1p7b', 'Distilled from TaH+ 1.7B'),
              ('distilled_8b', 'Distilled from Qwen3-8B'), ('restyled_8b', 'Restyled 8B teacher'))
    rows = []
    for key, label in labels:
        a = d[key]
        assert a['strong_model'] == 'TaH-plus-1.7B' and a['problems'] == 400
        # the second pass moves a token onto the strong model's choice (fixed) or away from it (broken)
        assert abs(a['top1_agreement_after_pass1'] + a['fixed'] - a['broken'] - a['top1_agreement_after_pass2']) < 1e-9, key
        rows.append([label, f"{a['second_pass_rows']:,}", pp(a['top1_agreement_after_pass1']), pp(a['top1_agreement_after_pass2']),
                     pp(a['fixed']), pp(a['broken'])])
        values[f'ag_{key}_rows'] = f"{a['second_pass_rows']:,}"
        values[f'ag_{key}_p1'] = pp(a['top1_agreement_after_pass1'], 0)
        values[f'ag_{key}_p2'] = pp(a['top1_agreement_after_pass2'], 0)
        values[f'ag_{key}_fixed'] = pp(a['fixed'], 0)
        values[f'ag_{key}_broken'] = pp(a['broken'], 0)
    headers = ['Run', 'Tokens with a second pass', 'Agreement after the first pass (%)', 'Agreement after both passes (%)',
               'Moved onto the 1.7B choice (%)', 'Moved away from it (%)']
    values['agreement_table'] = table('agreement', headers, rows, 'lrrrrr')
    analysis['agreement'] = d


# ---------------------------------------------------------------- 3. capacity and data

def capacity_section(values, analysis):
    d = read('capacity.json')
    top, topk = d['top1'], d['topk']
    rows = []

    def points(run):
        ev = run['evaluations']
        start = ev[0]
        best = [e for e in ev if e['best']][-1]
        end = ev[-1]
        return start, best, end

    for label, run in (('Trained on the teacher\'s top token', top), ('Trained on its top 20 tokens', topk)):
        start, best, end = points(run)
        s = run['settings']
        assert s['train_problems'] == 200 and s['epochs'] == end['epoch'] == 30 and s['validation_problems'] == 100
        rows.append([label, f"{pp(start['train_set']['top1_two_passes'])} / {pp(best['train_set']['top1_two_passes'])} / {pp(end['train_set']['top1_two_passes'])}",
                     f"{pp(start['validation']['top1_two_passes'])} / {pp(best['validation']['top1_two_passes'])} / {pp(end['validation']['top1_two_passes'])}",
                     f"epoch {best['epoch']}"])
    first_pass_val = top['evaluations'][0]['validation']['top1_one_pass']
    values['capacity_table'] = table('capacity', ['Adapter trained on 200 problems for 30 epochs',
                                                  'Training problems: start / best epoch / end (%)',
                                                  'Validation problems: start / best epoch / end (%)', 'Best epoch (by validation loss)'],
                                     rows, 'lrrr')
    start, best, end = points(top)
    values.update(cap_train_start=pp(start['train_set']['top1_two_passes']), cap_train_best=pp(best['train_set']['top1_two_passes']),
                  cap_train_end=pp(end['train_set']['top1_two_passes']), cap_val_start=pp(start['validation']['top1_two_passes']),
                  cap_val_best=pp(best['validation']['top1_two_passes']), cap_val_end=pp(end['validation']['top1_two_passes']),
                  cap_val_pass1=pp(first_pass_val), cap_best_epoch=str(best['epoch']),
                  cap_val_gain=pp(best['validation']['top1_two_passes'] - first_pass_val, 0))
    scaling = []
    rows = []
    for n, key in ((200, 'n200'), (800, 'n800'), (1600, 'n1600'), (3595, 'n3595')):
        run = d[key]
        s = run['settings']
        assert s['train_problems'] == n and s['validation_problems'] == 400 and s['epochs'] == 3
        ev = run['evaluations']
        best = [e for e in ev if e['best']][-1]
        end = ev[-1]
        ref = ev[0]['validation']['top1_one_pass']
        scaling.append(dict(problems=n, best=best['validation']['top1_two_passes'], end=end['validation']['top1_two_passes'], first_pass=ref))
        rows.append([f'{n:,}', pp(ref), pp(best['validation']['top1_two_passes']), pp(end['validation']['top1_two_passes']),
                     pp(best['validation']['top1_two_passes'] - ref, 1, True)])
    values['scaling_table'] = table('scaling', ['Training problems', 'First pass alone (%)', 'After both passes, best epoch (%)',
                                                'After both passes, last epoch (%)', 'Best epoch minus first pass (pp)'], rows, 'rrrrr')
    values.update(sc_gain_best=pp(scaling[-1]['best'] - scaling[0]['best'], 1, True), sc_gain_end=pp(scaling[-1]['end'] - scaling[0]['end'], 1, True),
                  sc_ratio=f"{scaling[-1]['problems'] / scaling[0]['problems']:.0f}", sc_best_200=pp(scaling[0]['best']),
                  sc_best_all=pp(scaling[-1]['best']), sc_first=pp(scaling[0]['first_pass']),
                  sc_over_first=pp(scaling[-1]['best'] - scaling[-1]['first_pass'], 1, True),
                  sc_val_n=str(d['n200']['settings']['validation_problems']))
    analysis['capacity'] = dict(points_top1=dict(zip(('start', 'best', 'end'), points(top))), scaling=scaling)


# ---------------------------------------------------------------- 4. distillation

def distillation_section(values, analysis, samples):
    off = read('distillation_offline.json')
    mass = read('mechanism/hesitation_mass.json')
    rows, out = [], {}
    variants = (('original', 'Original (baseline)', SEEDS), ('router', 'Router', SEEDS),
                ('distilled_1p7b', 'Distilled from TaH+ 1.7B', SEEDS), ('distilled_8b', 'Distilled from Qwen3-8B', SEEDS),
                ('restyled_8b', 'Restyled 8B teacher (seed 42 only)', (42,)))
    for variant, label, seeds in variants:
        cells, out[variant] = [], {}
        for bench, _ in BENCH:
            if variant == 'original':
                acc, cap = level(samples, 'original', bench, seeds), level(samples, 'original', bench, seeds, 2)
                cells += [f'{pp(acc)} (baseline)', f'{pp(cap)} (baseline)']
                out[variant][bench] = dict(accuracy=acc, capped=cap)
                continue
            # a one-seed run is compared with the original on the same seed
            a = difference(samples, 'original', variant, bench, seeds)
            c = difference(samples, 'original', variant, bench, seeds, 2)
            out[variant][bench] = dict(accuracy=a, capped=c)
            cells += [f"{pp(a['b'])} ({ci_text(a)})", f"{pp(c['b'])} ({ci_text(c)})"]
        if variant in off:
            o = off[variant]
            first, best = o['evaluations'][0]['validation'], o['best_validation']
            out[variant]['offline'] = dict(ce_before=first['teacher_ce_two_passes'], ce_after=best['teacher_ce_two_passes'],
                                           helps_before=first['second_pass_helps'], helps_after=best['second_pass_helps'])
        rows.append([label] + cells)
    headers = ['Run', 'GSM8K accuracy % (diff vs original, pp [95% CI])', 'GSM8K answers cut at the cap % (diff [CI])',
               'MATH500 accuracy % (diff [CI])', 'MATH500 answers cut at the cap % (diff [CI])']
    values['distill_table'] = table('distillation', headers, rows, 'lrrrr')
    g, m = out['distilled_8b']['gsm8k'], out['distilled_8b']['math500']
    rg = out['restyled_8b']['gsm8k']
    values['d8_g_cap_s42'] = pp(difference(samples, 'original', 'distilled_8b', 'gsm8k', (42,), 2)['diff'], 1, True)
    values['d8_g_fin'] = pp(finished_accuracy(samples, 'distilled_8b', 'gsm8k'))
    values['d8_g_orig_fin'] = pp(finished_accuracy(samples, 'original', 'gsm8k'))
    values.update(
        d8_g_cap=f"{pp(g['capped']['diff'], 0, True)}", d8_m_cap=f"{pp(m['capped']['diff'], 0, True)}",
        d8_g_acc=ci_text(g['accuracy']), d8_g_capshare=pp(g['capped']['b']), d8_g_orig_capshare=pp(g['capped']['a']),
        rs_g_cap=pp(rg['capped']['diff'], 1, True), rs_g_acc=ci_text(rg['accuracy']),
        d8_ce_before=f"{off['distilled_8b']['evaluations'][0]['validation']['teacher_ce_two_passes']:.2f}",
        d8_ce_after=f"{off['distilled_8b']['best_validation']['teacher_ce_two_passes']:.2f}",
        d8_help_before=pp(off['distilled_8b']['evaluations'][0]['validation']['second_pass_helps'], 0),
        d8_help_after=pp(off['distilled_8b']['best_validation']['second_pass_helps'], 0),
        d17_ce_before=f"{off['distilled_1p7b']['evaluations'][0]['validation']['teacher_ce_two_passes']:.2f}",
        d17_ce_after=f"{off['distilled_1p7b']['best_validation']['teacher_ce_two_passes']:.2f}",
        d17_g_acc=ci_text(out['distilled_1p7b']['gsm8k']['accuracy']), d17_m_acc=ci_text(out['distilled_1p7b']['math500']['accuracy']))
    t = mass['teachers']
    wait = {k: t[k]['expected_counts']['Wait'] for k in t}
    values.update(hm_17=f"{100 * t['teacher_1p7b']['hesitation_mass']:.2f}", hm_8=f"{100 * t['teacher_qwen3_8b']['hesitation_mass']:.2f}",
                  hm_rs=f"{100 * t['teacher_restyled_8b']['hesitation_mass']:.2f}", hm_problems=str(mass['problems']),
                  hm_wait_own=f"{mass['own_text_counts']['Wait']:,}", hm_wait_17=f"{wait['teacher_1p7b']:,.0f}",
                  hm_wait_8=f"{wait['teacher_qwen3_8b']:,.0f}",
                  hm_however_17=f"{t['teacher_1p7b']['expected_counts']['However']:,.0f}",
                  hm_however_8=f"{t['teacher_qwen3_8b']['expected_counts']['However']:,.0f}",
                  hm_n_tokens=str(len(mass['hesitation_token_ids'])), hm_positions=f"{mass['answer_positions']:,}",
                  hm_ratio=f"{t['teacher_qwen3_8b']['hesitation_mass'] / t['teacher_1p7b']['hesitation_mass']:.2f}")
    analysis['distillation'] = dict(results=out, hesitation=mass['teachers'])


# ---------------------------------------------------------------- 5. token cap

def cap_section(values, analysis, samples):
    s = (42,)
    rows, out = [], {}
    plan = (('gsm8k', 'GSM8K', (('original', 4096, None), ('original_16k', 16384, None), ('router_16k', 16384, 'original_16k'),
                                ('distilled_8b_16k', 16384, 'original_16k'))),
            ('math500', 'MATH500', (('original', 8192, None), ('original_16k', 16384, None), ('router_16k', 16384, 'original_16k'),
                                    ('distilled_8b_16k', 16384, 'original_16k'))))
    names = {'original': 'Original', 'original_16k': 'Original', 'router_16k': 'Router', 'distilled_8b_16k': 'Distilled from Qwen3-8B'}
    for bench, label, runs in plan:
        out[bench] = {}
        for variant, cap, same in runs:
            acc, capped = level(samples, variant, bench, s), level(samples, variant, bench, s, 2)
            std = difference(samples, 'original', variant, bench, s) if variant != 'original' else None
            sc = difference(samples, same, variant, bench, s) if same and variant != same else None
            out[bench][variant] = dict(cap=cap, accuracy=acc, capped=capped, vs_standard=std, vs_same_cap=sc)
            diff = 'reference' if variant == 'original' else (ci_text(std) if variant == 'original_16k' else ci_text(sc))
            rows.append([label, names[variant], f'{cap:,}', pp(acc), pp(capped), diff])
        rows.append([''] * 6)
    rows.pop()
    headers = ['Benchmark', 'Run (seed 42)', 'Token cap', 'Accuracy (%)', 'Answers cut at the cap (%)',
               'Accuracy difference (pp [95% CI])']
    values['cap_table'] = table('token_cap', headers, rows, 'llrrrr')
    g, m = out['gsm8k'], out['math500']
    cost = lambda o: difference(samples, 'original', 'original_16k', o, s)
    cg, cm = cost('gsm8k'), cost('math500')
    values.update(cap_g_gain=ci_text(cg), cap_m_gain=ci_text(cm), cap_g_gain_pp=pp(cg['diff'], 1, True), cap_m_gain_pp=pp(cm['diff'], 1, True),
                  cap_g_cut_from=pp(g['original']['capped']), cap_g_cut_to=pp(g['original_16k']['capped']),
                  cap_m_cut_from=pp(m['original']['capped']), cap_m_cut_to=pp(m['original_16k']['capped']),
                  cap_m_router=ci_text(m['router_16k']['vs_same_cap']), cap_g_d8=ci_text(g['distilled_8b_16k']['vs_same_cap']),
                  cap_d8_g_cut_std=pp(level(samples, 'distilled_8b', 'gsm8k', s, 2)), cap_d8_g_cut_16=pp(g['distilled_8b_16k']['capped']),
                  cap_avg=pp((cg['diff'] + cm['diff']) / 2, 1))
    analysis['token_cap'] = out


# ---------------------------------------------------------------- 6. on-policy and RL

def retrain_section(values, analysis, samples):
    rl = read('rl_training.json')
    rows, out = [], {}
    for variant, label in (('original', 'Original (baseline)'), ('onpolicy', 'On-policy distillation round'), ('rl', 'Sequence-level RL')):
        cells, out[variant] = [], {}
        for bench, _ in BENCH:
            if variant == 'original':
                acc = level(samples, 'original', bench, SEEDS)
                cells += [f'{pp(acc)} (baseline)', '']
                out[variant][bench] = dict(accuracy=acc)
                continue
            a = difference(samples, 'original', variant, bench, SEEDS)
            out[variant][bench] = dict(accuracy=a)
            cells += [pp(a['b']), ci_text(a)]
        rows.append([label] + cells)
    headers = ['Run (three seeds)', 'GSM8K accuracy (%)', 'GSM8K diff vs original (pp [95% CI])', 'MATH500 accuracy (%)',
               'MATH500 diff vs original (pp [95% CI])']
    values['retrain_table'] = table('retraining', headers, rows, 'lrrrr')
    steps = rl['steps']
    s = rl['settings']
    assert len(steps) == s['steps']
    per_step = sum(x['seconds'] for x in steps) / len(steps)
    generate = sum(x['generate_seconds'] for x in steps) / len(steps)
    total_h = sum(x['seconds'] for x in steps) / 3600
    answers = s['problems'] * s['group']
    mean_tokens = sum(x['mean_tokens'] for x in steps) / len(steps)
    used = sum(x['rollouts_used'] for x in steps) / len(steps)
    collection = rl['onpolicy_collection']
    values.update(
        rl_steps=str(s['steps']), rl_problems=str(s['problems']), rl_group=str(s['group']), rl_answers=str(answers),
        rl_step_s=f'{per_step:,.0f}', rl_gen_share=f'{100 * generate / per_step:.0f}', rl_hours=f'{total_h:.1f}',
        rl_tokens=f'{mean_tokens:,.0f}', rl_used=f'{used:,.0f}', rl_used_share=f'{100 * used / answers:.0f}',
        rl_total_used=f"{sum(x['rollouts_used'] for x in steps):,}", rl_pool=f"{s['pool_size']:,}",
        rl_ten=f'{10 * total_h:.0f}', rl_mem=f"{s['memory_fraction']:g}", rl_batch=str(s['batch_size']),
        rl_cap=f"{s['max_new_tokens']:,}", rl_trunc=pp(sum(x['truncated'] for x in steps) / len(steps), 0),
        op_hours=f"{collection['seconds_this_run'] / 3600:.1f}", op_answers=f"{collection['completed_problems']:,}",
        op_tokens=f"{collection['tokens_this_run'] / 1e6:.1f}M", op_tps=f"{collection['tokens_per_second']:.0f}",
        op_g=ci_text(out['onpolicy']['gsm8k']['accuracy']), op_m=ci_text(out['onpolicy']['math500']['accuracy']),
        rl_g=ci_text(out['rl']['gsm8k']['accuracy']), rl_m=ci_text(out['rl']['math500']['accuracy']))
    analysis['retraining'] = dict(results=out, rl=dict(seconds_per_step=per_step, generate_seconds=generate, hours=total_h,
                                                       answers_per_step=answers, mean_tokens=mean_tokens, rollouts_used=used))


def runtime_section(values, runs_meta):
    runs = runs_meta['runs']
    hours = lambda x: f'{x / 3600:.1f} h'
    ce = read('ceiling_engine.json')
    values['rt_ceiling'] = hours(ce['gsm8k']['wall_seconds'] + ce['math500']['wall_seconds'])
    values['rt_agreement'] = hours(sum(v['wall_seconds'] for v in read('agreement.json').values()))
    cap = read('capacity.json')
    values['rt_capacity'] = hours(cap['top1']['training_seconds'] + cap['topk']['training_seconds'])
    values['rt_scaling'] = hours(sum(cap[k]['training_seconds'] for k in ('n200', 'n800', 'n1600', 'n3595')))
    t = [v['training_seconds'] / 60 for v in read('distillation_offline.json').values()]
    values['rt_distill'] = f'{min(t):.0f}-{max(t):.0f} min'
    per = {}
    for r in runs.values():
        if r['variant'] in ('distilled_1p7b', 'distilled_8b', 'restyled_8b', 'rl'):
            per[(r['variant'], r['seed'])] = per.get((r['variant'], r['seed']), 0) + r['wall_seconds']
    values['rt_eval'] = f'{min(per.values()) / 3600:.1f}-{max(per.values()) / 3600:.1f} h'
    values['rt_longcap'] = hours(sum(r['wall_seconds'] for r in runs.values() if r['variant'].endswith('_16k')))


def paper_section(values):
    p = read('paper.json')
    values.update(paper_std=f"{p['standard_depth1']:.1f}", paper_full=f"{p['tah_plus_depth2']:.1f}",
                  paper_restricted=f"{p['tah_plus_depth1_at_inference']:.1f}",
                  paper_gain=f"{p['tah_plus_depth2'] - p['standard_depth1']:.1f}",
                  paper_inference=f"{p['tah_plus_depth2'] - p['tah_plus_depth1_at_inference']:.1f}",
                  paper_kept=f"{p['tah_plus_depth1_at_inference'] - p['standard_depth1']:.1f}",
                  paper_share=f"{100 * (p['tah_plus_depth2'] - p['tah_plus_depth1_at_inference']) / (p['tah_plus_depth2'] - p['standard_depth1']):.0f}")


# ---------------------------------------------------------------- main

def main():
    TABLES.mkdir(exist_ok=True)
    manifest = verify()
    runs_meta = read('runs.json')
    samples = load_samples()
    check_runs(runs_meta, samples)
    values, analysis = {}, {}
    ceiling_section(values, analysis, samples)
    agreement_section(values, analysis)
    capacity_section(values, analysis)
    distillation_section(values, analysis, samples)
    cap_section(values, analysis, samples)
    retrain_section(values, analysis, samples)
    paper_section(values)
    runtime_section(values, runs_meta)
    values['bootstrap'] = f'{BOOTSTRAP:,}'
    values['data_file_count'] = str(len(manifest['files']) + 1)
    values['seeds'] = ', '.join(map(str, SEEDS))
    values['orig_gsm8k'] = pp(level(samples, 'original', 'gsm8k', SEEDS))
    values['orig_math500'] = pp(level(samples, 'original', 'math500', SEEDS))
    (TABLES / 'analysis.json').write_text(json.dumps(analysis, indent=2, sort_keys=True) + '\n')
    template = (ROOT / 'README.template.md').read_text()
    missing = set(re.findall(r'\{\{(\w+)\}\}', template)) - values.keys()
    if missing:
        raise ValueError('Unfilled template fields: ' + ', '.join(sorted(missing)))
    (ROOT / 'README.md').write_text(re.sub(r'\{\{(\w+)\}\}', lambda m: values[m[1]], template))
    print(f'Verified {len(manifest["files"])} curated data files; wrote README.md and tables.')


if __name__ == '__main__':
    main()
