#!/usr/bin/env python3
"""Deterministic CPU analysis of chapter 3 (bandit router). Reads only data/; standard library.

Writes README.md (from README.template.md), tables/*.tex (booktabs), tables/analysis.json and
figures/paired_difference.pdf. A second run is byte-identical.
Run `python report/3-bandit-router/analyze.py` from any working directory (Python 3.10; the
bootstrap uses the standard library's random generator, whose stream is fixed within a minor version).
"""
import csv
import hashlib
import io
import json
import lzma
import math
import random
import re
import statistics as st
import sys
from itertools import repeat
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
TABLES = ROOT / 'tables'
FIGURES = ROOT / 'figures'
SEEDS = (42, 1234, 2024)
BOOTSTRAP = 10000          # problem-level resamples
BOOTSTRAP_SEED = 0
SELECTED = 'decider_warm_teacher_logistic/lambda_0.2'

# (group, display name, paper key). The first nine are the main comparison (TaH2 code prompt, as in chapter 2).
MAIN = [('gsm8k', 'GSM8K', 'gsm8k'), ('math500', 'MATH500', 'math500'), ('amc23', 'AMC23', 'amc23'),
        ('olympiadbench', 'OlympiadBench', 'olympiadbench'), ('aime25', 'AIME25', 'aime25'),
        ('gpqa', 'GPQA-Diamond', 'gpqa'), ('mmlu_stem', 'MMLU-STEM', 'mmlu_stem'),
        ('tah2_humaneval_plus', 'HumanEval+ (TaH2 prompt)', 'humaneval'),
        ('tah2_mbpp_plus', 'MBPP+ (TaH2 prompt)', 'mbpp')]
HARNESS = [('humaneval_plus', 'HumanEval+ (harness prompt)', 'humaneval'),
           ('mbpp_plus', 'MBPP+ (harness prompt)', 'mbpp')]
MATH_GROUPS = ('gsm8k', 'math500', 'amc23', 'aime25', 'olympiadbench')
NAMES = {g: n for g, n, _ in MAIN + HARNESS}
PAPER_KEY = {g: k for g, _, k in MAIN + HARNESS}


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
    """(who, seed, group) -> {problem_id: [(sample, correct, output_tokens, pass_tokens, two_pass_tokens)]}"""
    text = lzma.decompress(raw('benchmarks/samples.csv.xz')).decode()
    runs = {}
    for r in csv.DictReader(io.StringIO(text)):
        run = runs.setdefault((r['who'], int(r['seed']), r['group']), {})
        run.setdefault(r['problem_id'], []).append(
            (int(r['sample']), int(r['correct']), int(r['output_tokens']), int(r['pass_tokens']),
             int(r['two_pass_tokens']), int(r['capped'])))
    return runs


def check_runs(runs_meta, samples):
    """Every run used the registered settings; sample coverage is complete and duplicate-free."""
    for name, r in runs_meta['runs'].items():
        assert r['backend'] == 'tah_engine' and r['dtype'] == 'bfloat16'
        assert (r['temperature'], r['top_p'], r['top_k']) == (0.6, 0.95, 20), name
        assert r['threshold'] == (0.85 if r['who'] == 'base' else 0.38671875), name
        assert r['model'] == ('models/TaH-plus-0.6B' if r['who'] == 'base' else 'models/TaH-plus-0.6B-bandit-v2')
        data = samples[(r['who'], r['seed'], r['group'])]
        assert len(data) == r['problems'] and sum(len(v) for v in data.values()) == r['samples'] == r['expected_samples']
        assert all(sorted(s[0] for s in v) == list(range(r['repeat_size'])) for v in data.values()), name
        assert r['code_prompt'] == ('tah2' if r['group'].startswith('tah2_') else 'harness') or r['dataset'] not in (
            'humaneval', 'mbpp'), name


# ---------------------------------------------------------------- statistics

def per_problem(samples, who, group, seeds=SEEDS):
    """problem_id -> accuracy pooled over the seeds and the samples of each problem."""
    total = {}
    for seed in seeds:
        for pid, rows in samples[(who, seed, group)].items():
            t = total.setdefault(pid, [0, 0])
            t[0] += sum(r[1] for r in rows)
            t[1] += len(rows)
    return {pid: c / n for pid, (c, n) in total.items()}


def sign_test(better, worse):
    """Exact two-sided sign test (binomial, p = 1/2) on the problems that differ."""
    m, k = better + worse, min(better, worse)
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0


def normal_p(z):
    return 2 * (1 - st.NormalDist().cdf(abs(z)))


def bootstrap_interval(diff):
    """Percentile 95% interval of the mean difference over problem resamples (10,000, fixed seed)."""
    n = len(diff)
    pick = random.Random(BOOTSTRAP_SEED)._randbelow
    get = diff.__getitem__
    means = sorted(sum(map(get, map(pick, repeat(n, n)))) / n for _ in range(BOOTSTRAP))
    return means[int(0.025 * BOOTSTRAP)], means[int(0.975 * BOOTSTRAP)]


def paired(samples, group):
    base, router = per_problem(samples, 'base', group), per_problem(samples, 'router', group)
    if set(base) != set(router):
        raise ValueError('Problem sets differ: ' + group)
    ids = sorted(base)
    b = [base[i] for i in ids]
    r = [router[i] for i in ids]
    diff = [y - x for x, y in zip(b, r)]
    n = len(ids)
    mean = sum(diff) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diff) / (n - 1))
    se = sd / math.sqrt(n)
    lo, hi = bootstrap_interval(diff)
    better, worse = sum(d > 0 for d in diff), sum(d < 0 for d in diff)
    two, tokens, seed_acc, seed_two = {}, {}, {}, {}
    for who in ('base', 'router'):
        two[who] = tokens[who] = 0
        seed_acc[who], seed_two[who] = [], []
        for seed in SEEDS:
            rows = [x for v in samples[(who, seed, group)].values() for x in v]
            seed_acc[who].append(sum(x[1] for x in rows) / len(rows))
            t, w = sum(x[3] for x in rows), sum(x[4] for x in rows)
            seed_two[who].append(w / t)
            two[who] += w
            tokens[who] += t
    cap_seed = {who: [st.mean(x[5] for v in samples[(who, seed, group)].values() for x in v) for seed in SEEDS]
                for who in ('base', 'router')}
    cap_rate = {who: st.mean(cap_seed[who]) for who in cap_seed}
    return dict(group=group, problems=n, samples_per_problem=len(samples[('base', SEEDS[0], group)][ids[0]]),
                base=sum(b) / n, router=sum(r) / n, diff=mean, se=se, ci=[lo, hi], z=mean / se,
                p_normal=normal_p(mean / se), better=better, worse=worse, tied=n - better - worse,
                sign_p=sign_test(better, worse),
                seed_diff=[a - c for a, c in zip(seed_acc['router'], seed_acc['base'])],
                two_pass={w: two[w] / tokens[w] for w in two}, two_pass_seed=seed_two, cap_rate=cap_rate, cap_seed=cap_seed)


def holm(pvalues):
    """Holm step-down adjusted p-values for a dict name -> p."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


# ---------------------------------------------------------------- formatting

def pp(x, digits=2, sign=False):
    text = f'{100 * x:.{digits}f}'
    if text.lstrip('-').strip('0.') == '':
        text = text.lstrip('-')
    if sign and not text.startswith('-'):
        text = '+' + text
    return text


def num(x, digits=4, sign=False):
    text = f'{x:.{digits}f}'
    return '+' + text if sign and not text.startswith('-') else text


def pval(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def esc(s):
    return ''.join({'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '_': r'\_', '#': r'\#', '$': r'\$',
                    '{': r'\{', '}': r'\}', '±': r'$\pm$', '×': r'$\times$', '→': r'$\to$', '−': '-',
                    '≈': r'$\approx$', '`': '', '≥': r'$\geq$', 'Δ': r'$\Delta$'}.get(c, c) for c in str(s))


def table(name, headers, body, align=None):
    body = [[str(c) for c in row] for row in body]
    tex = ['% Generated by analyze.py; requires booktabs.', r'\begin{tabular}{' + (align or 'l' * len(headers)) + '}',
           r'\toprule', ' & '.join(map(esc, headers)) + r' \\', r'\midrule']
    tex += [r'\midrule' if row[0] == '' else ' & '.join(map(esc, row)) + r' \\' for row in body]
    tex += [r'\bottomrule', r'\end{tabular}', '']
    (TABLES / (name + '.tex')).write_text('\n'.join(tex))
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(row) + ' |' for row in body if row[0] != ''])


# ---------------------------------------------------------------- figure (deterministic vector PDF)

def pdf_figure(path, rows, title, xmin, xmax, step, xlabel):
    """Dot-and-whisker chart. rows: (label, mean, low, high, style) in pp; style 'main', 'harness' or 'average'."""
    blue, grey, ink, muted, grid = '0.165 0.471 0.839', '0.55 0.55 0.55', '0.043 0.043 0.043', '0.322 0.318 0.306', '0.86 0.86 0.85'
    row_h, x0, x1 = 24, 215, 535
    top = 40 + row_h * len(rows) + 56
    width = 570

    def x(v):
        return x0 + (x1 - x0) * (v - xmin) / (xmax - xmin)

    def text(px, py, s, size=9, color=ink):
        s = s.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        return f'{color} rg BT /F1 {size} Tf {px:.2f} {py:.2f} Td ({s}) Tj ET\n'

    def circle(cx, cy, r, fill=True):
        k = 0.5523 * r
        return (f'{cx + r:.2f} {cy:.2f} m {cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c '
                f'{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c '
                f'{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c '
                f'{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {"f" if fill else "S"}\n')

    def diamond(cx, cy, r):
        return f'{cx:.2f} {cy + r:.2f} m {cx + r:.2f} {cy:.2f} l {cx:.2f} {cy - r:.2f} l {cx - r:.2f} {cy:.2f} l h f\n'

    s = text(20, top - 22, title, 12)
    s += text(20, top - 38, 'Dot: estimate; line: 95% confidence interval. Right of zero: router better.', 8.5, muted)
    bottom = top - 56 - row_h * len(rows)
    tick = xmin
    while tick <= xmax + 1e-9:
        s += f'{grid} RG 0.5 w {x(tick):.2f} {bottom:.2f} m {x(tick):.2f} {top - 52:.2f} l S\n'
        s += text(x(tick) - 6, bottom - 13, f'{tick:+g}' if tick else '0', 8, muted)
        tick += step
    s += f'{ink} RG 1 w {x(0):.2f} {bottom:.2f} m {x(0):.2f} {top - 52:.2f} l S\n'
    s += text(x0 + (x1 - x0) / 2 - 90, bottom - 28, xlabel, 8.5, muted)
    for i, (label, mean, lo, hi, style) in enumerate(rows):
        y = top - 56 - row_h * i - row_h / 2
        color = grey if style == 'harness' else blue
        s += text(20, y - 3, label, 9, muted if style == 'harness' else ink)
        s += f'{color} RG 2 w {x(lo):.2f} {y:.2f} m {x(hi):.2f} {y:.2f} l S\n'
        s += f'{color} rg ' + (diamond(x(mean), y, 5) if style == 'average' else circle(x(mean), y, 4))
    content = s.encode('ascii')
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>', b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
               f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {top}] /Resources << /Font << /F1 4 0 R >> >> '
               f'/Contents 5 0 R >>'.encode(),
               b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
               f'<< /Length {len(content)} >>\nstream\n'.encode() + content + b'endstream']
    out = bytearray(b'%PDF-1.4\n')
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n'
    start = len(out)
    out += f'xref\n0 {len(objects) + 1}\n0000000000 65535 f \n'.encode()
    for offset in offsets:
        out += f'{offset:010d} 00000 n \n'.encode()
    out += f'trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n'.encode()
    path.write_bytes(out)


# ---------------------------------------------------------------- sections

def offline_section(values, analysis):
    off = read('offline/test.json')
    base = off['baselines']
    matched = off['matched']['imitation_budget']
    imitation = base['imitation']['token_nll']
    primary = off['comparisons'][f'primary:{SELECTED}_vs_imitation_matched']
    entropy = off['comparisons'][f'{SELECTED}_vs_entropy_matched']
    router_nll = matched[SELECTED]['token_nll']
    rel = lambda v: f'{100 * (imitation - v) / imitation:+.2f}%'
    rate = lambda f: f'{100 * f:.2f}%'
    rows = [
        ['Always one pass', rate(base['always_1']['continue_fraction']), num(base['always_1']['token_nll']), rel(base['always_1']['token_nll'])],
        ['Entropy rule (continue when the next token is most uncertain)', rate(matched['entropy']['continue_fraction']), num(matched['entropy']['token_nll']), rel(matched['entropy']['token_nll'])],
        ['Checkpoint decider (baseline, "imitation")', rate(base['imitation']['continue_fraction']), num(imitation), 'baseline'],
        ['Trained router (decider-shaped, warm-started)', rate(matched[SELECTED]['continue_fraction']), num(router_nll), rel(router_nll)],
        ['Teacher oracle (ceiling)', rate(matched['oracle_teacher']['continue_fraction']), num(matched['oracle_teacher']['token_nll']), rel(matched['oracle_teacher']['token_nll'])],
        ['Reference oracle (ceiling)', rate(matched['oracle_reference']['continue_fraction']), num(matched['oracle_reference']['token_nll']), rel(matched['oracle_reference']['token_nll'])],
    ]
    values['offline_table'] = table('offline_matched', ['Rule', 'Tokens with a second pass', 'Token loss (NLL)', 'Loss reduction vs decider (negative = worse)'],
                                    rows, 'lrrr')
    budgets = []
    for key in ('imitation_budget', '0.05', '0.1', '0.2'):
        m = off['matched'][key]
        budgets.append([rate(m['budget']), num(m['entropy']['token_nll']), num(m[SELECTED]['token_nll']),
                        num(m['oracle_teacher']['token_nll']), num(m['oracle_reference']['token_nll'])])
    values['budget_table'] = table('offline_budgets', ['Tokens with a second pass', 'Entropy rule', 'Trained router',
                                                      'Teacher oracle', 'Reference oracle'], budgets, 'rrrrr')
    lo, hi = primary['problem_bootstrap_nll_gain_95_interval']
    values.update(
        off_problems=f"{off['test']['problems']:,}", off_tokens=f"{off['test']['tokens'] / 1e6:.2f}M",
        off_rate=rate(off['test']['imitation_continue_fraction']),
        off_gain_rel=f"{primary['relative_nll_reduction_percent']:.2f}", off_gain=num(primary['nll_gain'], 5),
        off_ci=f'[{num(lo, 5, True)}, {num(hi, 5, True)}]',
        off_better=str(primary['problems_improved']), off_worse=str(primary['problems_worsened']),
        off_tied=str(primary['problems_tied']),
        off_vs_entropy=f"{entropy['relative_nll_reduction_percent']:.2f}",
        off_teacher_oracle_rel=f"{100 * (imitation - matched['oracle_teacher']['token_nll']) / imitation:.1f}",
        off_reference_oracle_rel=f"{100 * (imitation - matched['oracle_reference']['token_nll']) / imitation:.0f}",
        off_share_of_ceiling=f"{100 * primary['nll_gain'] / (imitation - matched['oracle_teacher']['token_nll']):.0f}",
        off_params=f"{off['training']['parameters'] / 1e6:.1f}M",
        off_train_rows=f"{off['training']['train_rows'] / 1e6:.2f}M", off_val_rows=f"{off['training']['validation_rows'] / 1e6:.2f}M",
        off_n_train=f"{off['split_problems']['train']:,}", off_n_val=f"{off['split_problems']['validation']:,}",
        off_n_total=f"{sum(off['split_problems'].values()):,}",
        off_epoch=str(off['training']['selected_epoch']), off_penalty=f"{off['training']['selected_penalty']:g}")
    bandit = off['comparisons']['secondary:all_teacher/lambda_0.2_vs_imitation_matched']
    logistic = off['comparisons']['primary:all_teacher_logistic/lambda_0.2_vs_imitation_matched']
    values.update(abl_bandit=f"{bandit['relative_nll_reduction_percent']:+.2f}",
                  abl_logistic=f"{logistic['relative_nll_reduction_percent']:+.2f}")
    analysis['offline'] = dict(primary=primary, entropy=entropy, ablation=dict(bandit=bandit, logistic=logistic))


def export_section(values, analysis):
    e, p = read('export/export.json'), read('export/parity.json')
    rows = [['Threshold (bfloat16)', f"{e['threshold']:g}"],
            ['Validation: tokens continued / loss, router', f"{100 * e['validation']['continue_fraction']:.2f}% / {e['validation']['token_nll']:.4f}"],
            ['Validation: tokens continued / loss, checkpoint decider', f"{100 * e['validation_imitation']['continue_fraction']:.2f}% / {e['validation_imitation']['token_nll']:.4f}"],
            ['Held-out: tokens continued / loss, router', f"{100 * e['held_out']['continue_fraction']:.2f}% / {e['held_out']['token_nll']:.4f}"],
            ['Held-out: tokens continued / loss, checkpoint decider', f"{100 * e['held_out_imitation']['continue_fraction']:.2f}% / {e['held_out_imitation']['token_nll']:.4f}"],
            ['bfloat16 replica vs float32 router: decisions that differ (validation)', f"{100 * e['bf16_vs_float32']['decision_disagreement']:.3f}%"],
            [f"Engine run vs float32 router: decisions that differ ({p['tokens']:,} tokens, {p['problems']} problems)", f"{p['disagreement_vs_float32_percent']:.3f}%"],
            ['Engine run vs bfloat16 replica: decisions that differ', f"{p['disagreement_vs_bf16_replica_percent']:.3f}%"]]
    values['export_table'] = table('export_parity', ['Check', 'Value'], rows, 'lr')
    values.update(export_threshold=f"{e['threshold']:g}", parity_tokens=f"{p['tokens']:,}", parity_problems=str(p['problems']),
                  parity_float=f"{p['disagreement_vs_float32_percent']:.3f}", parity_bf16=f"{p['disagreement_vs_bf16_replica_percent']:.3f}")
    analysis['export'] = dict(export=e, parity=p)


def threshold_section(values, analysis, runs_meta, results):
    a = read('threshold/authors.json')
    m = a['math500']
    ours = results['math500']
    thresholds = sorted({v['threshold'] for v in a['thresholds'].values()})
    assert thresholds == [0.85] and len(a['thresholds']) == 9
    assert m['correct_by_authors'] == m['correct_regraded_with_our_grader'] == m['correct_by_authors_per_sample_flag']
    cap = lambda c, n: f'{100 * c / n:.1f}%'
    capr = lambda r, who: f"{100 * r['cap_rate'][who]:.1f}% (seeds {min(r['cap_seed'][who]) * 100:.1f}–{max(r['cap_seed'][who]) * 100:.1f}%)"
    rows = [["Authors' published run, threshold 0.85", f"{100 * m['two_pass_tokens'] / m['tokens']:.2f}%",
             cap(m['answers_at_cap'], m['problems']), f"{100 * m['correct_by_authors'] / m['problems']:.1f}% ({m['correct_by_authors']}/{m['problems']})"],
            ["Authors' answers, regraded with our grader", '', '', f"{100 * m['correct_regraded_with_our_grader'] / m['problems']:.1f}% ({m['correct_regraded_with_our_grader']}/{m['problems']})"],
            ['Our checkpoint decider, threshold 0.85 (3 seeds)', f"{pp(ours['two_pass']['base'])}%", capr(ours, 'base'), f"{pp(ours['base'], 1)}%"],
            ['Our router, matched rate (3 seeds)', f"{pp(ours['two_pass']['router'])}%", capr(ours, 'router'), f"{pp(ours['router'], 1)}%"]]
    values['threshold_table'] = table('operating_point', ['MATH500, TaH+ 0.6B', 'Tokens with a second pass', 'Answers stopped at the 8192-token limit', 'Accuracy'], rows, 'lrrr')
    values.update(auth_two=f"{100 * m['two_pass_tokens'] / m['tokens']:.2f}", auth_cap=f"{100 * m['answers_at_cap'] / m['problems']:.1f}",
                  auth_correct=str(m['correct_by_authors']), auth_problems=str(m['problems']),
                  our_two=pp(ours['two_pass']['base']), our_cap=f"{100 * ours['cap_rate']['base']:.1f}",
                  our_cap_min=f"{100 * min(ours['cap_seed']['base']):.1f}", our_cap_max=f"{100 * max(ours['cap_seed']['base']):.1f}",
                  our_cap_seed42=f"{100 * ours['cap_seed']['base'][0]:.1f}")
    analysis['threshold'] = dict(authors=m, thresholds=a['thresholds'])


def calibration_section(values, analysis):
    c = read('calibration/matched_rate.json')
    d = c['thr085']
    target = d['decider']['two_pass_fraction']
    rows = [['Checkpoint decider (target), threshold 0.85', '', f"{100 * target:.3f}%", f"{d['decider']['tokens']:,}"]]
    for i, t in enumerate(d['router_tried'], 1):
        rows.append([f'Router, bisection step {i}' + (' (chosen)' if t['threshold'] == d['chosen_threshold'] else ''),
                     f"{t['threshold']:g}", f"{100 * t['two_pass_fraction']:.3f}%", f"{t['tokens']:,}"])
    values['calibration_table'] = table('calibration', ['Generation of 256 validation questions', 'Router threshold', 'Tokens with a second pass', 'Generated tokens'], rows, 'lrrr')
    e = c['thr090']
    values.update(cal_target=f"{100 * target:.3f}", cal_chosen=f"{d['chosen_threshold']:g}",
                  cal_rate=f"{100 * d['chosen']['two_pass_fraction']:.3f}", cal_questions=str(d['questions']['count']),
                  cal_steps=str(len(d['router_tried'])), cal_low=f"{d['settings']['low']:g}", cal_high=f"{d['settings']['high']:g}",
                  cal090_target=f"{100 * e['decider']['two_pass_fraction']:.2f}",
                  cal090_chosen=f"{e['chosen_threshold']:g}", cal090_rate=f"{100 * e['chosen']['two_pass_fraction']:.2f}",
                  cal_max_new=f"{d['settings']['max_new_tokens']:,}")
    analysis['calibration'] = c


def benchmark_section(values, analysis, runs_meta, results, paper):
    main = {g: results[g] for g, _, _ in MAIN}
    adjusted = holm({g: main[g]['p_normal'] for g in main})
    for g in main:
        results[g]['holm_p'] = adjusted[g]
    paper_avg = st.mean(paper['scores'][PAPER_KEY[g]] for g, _, _ in MAIN)
    ids = [g for g, _, _ in MAIN]
    avg = dict(base=st.mean(main[g]['base'] for g in ids), router=st.mean(main[g]['router'] for g in ids))
    avg['diff'] = st.mean(main[g]['diff'] for g in ids)
    avg['se'] = math.sqrt(sum(main[g]['se'] ** 2 for g in ids)) / len(ids)   # independent benchmarks
    avg['ci'] = [avg['diff'] - 1.96 * avg['se'], avg['diff'] + 1.96 * avg['se']]
    avg['seed_diff'] = [st.mean(main[g]['seed_diff'][i] for g in ids) for i in range(len(SEEDS))]
    avg['better'] = sum(main[g]['better'] for g in ids)
    avg['worse'] = sum(main[g]['worse'] for g in ids)
    avg['sign_p'] = sign_test(avg['better'], avg['worse'])
    mathavg = dict(base=st.mean(main[g]['base'] for g in MATH_GROUPS), router=st.mean(main[g]['router'] for g in MATH_GROUPS),
                diff=st.mean(main[g]['diff'] for g in MATH_GROUPS),
                better=sum(main[g]['better'] for g in MATH_GROUPS), worse=sum(main[g]['worse'] for g in MATH_GROUPS))
    mathavg['sign_p'] = sign_test(mathavg['better'], mathavg['worse'])
    harness_avg = dict(base=st.mean([results[g]['base'] for g in ids if g not in ('tah2_humaneval_plus', 'tah2_mbpp_plus')]
                                    + [results['humaneval_plus']['base'], results['mbpp_plus']['base']]),
                       router=st.mean([results[g]['router'] for g in ids if g not in ('tah2_humaneval_plus', 'tah2_mbpp_plus')]
                                      + [results['humaneval_plus']['router'], results['mbpp_plus']['router']]))

    # Accuracy table.
    body = []
    for g, name, key in MAIN + HARNESS:
        r = results[g]
        if g == 'humaneval_plus':
            body.append([''] * 8)
        body.append([name, f"{r['problems']} × {r['samples_per_problem']}", pp(r['base']), pp(r['router']),
                     pp(r['diff'], 2, True), f"[{pp(r['ci'][0], 2, True)}, {pp(r['ci'][1], 2, True)}]",
                     ' / '.join(pp(x, 1, True) for x in r['seed_diff']), f"{paper['scores'][key]:.1f}"])
        if g == 'tah2_mbpp_plus':
            body.append(['Average of the nine', '', pp(avg['base']), pp(avg['router']), pp(avg['diff'], 2, True),
                         f"[{pp(avg['ci'][0], 2, True)}, {pp(avg['ci'][1], 2, True)}]",
                         ' / '.join(pp(x, 1, True) for x in avg['seed_diff']), f'{paper_avg:.2f}'])
            body.append(['Average of the five math benchmarks', '', pp(mathavg['base']), pp(mathavg['router']), pp(mathavg['diff'], 2, True), '', '', ''])
    headers = ['Benchmark', 'Problems × samples per seed', 'Decider (%)', 'Router (%)', 'Difference (pp)', '95% CI (pp)',
               'Difference per seed 42 / 1234 / 2024', 'Paper TaH+ (%)']
    values['bench_table'] = table('benchmarks', headers, body, 'lrrrrrrr')

    # Tests and realized second-pass shares.
    body = []
    for g, name, key in MAIN + HARNESS:
        r = results[g]
        if g == 'humaneval_plus':
            body.append([''] * 8)
        body.append([name, f"{r['better']} / {r['worse']}", pval(r['p_normal']),
                     pval(r['holm_p']) if g in main else 'not in the family', pval(r['sign_p']),
                     f"{pp(r['two_pass']['base'])} → {pp(r['two_pass']['router'])}",
                     pp(r['two_pass']['router'] - r['two_pass']['base'], 2, True),
                     f"{100 * r['cap_rate']['base']:.0f} / {100 * r['cap_rate']['router']:.0f}"])
        if g == 'tah2_mbpp_plus':
            body.append(['All nine pooled', f"{avg['better']} / {avg['worse']}", '', '', pval(avg['sign_p']), '', '', ''])
            body.append(['Five math benchmarks pooled', f"{mathavg['better']} / {mathavg['worse']}", '', '', pval(mathavg['sign_p']), '', '', ''])
    headers = ['Benchmark', 'Problems router better / worse', 'p (paired, nominal)', 'p (Holm-adjusted)', 'p (sign test)',
               'Tokens with a second pass: decider → router (%)', 'Change (pp)', 'Answers at the cap: decider / router (%)']
    values['tests_table'] = table('tests_two_pass', headers, body, 'lrrrrrrr')

    # Figure.
    fig = [(NAMES[g], 100 * results[g]['diff'], 100 * results[g]['ci'][0], 100 * results[g]['ci'][1], 'main') for g, _, _ in MAIN]
    fig.append(('Average of the nine', 100 * avg['diff'], 100 * avg['ci'][0], 100 * avg['ci'][1], 'average'))
    fig += [(NAMES[g], 100 * results[g]['diff'], 100 * results[g]['ci'][0], 100 * results[g]['ci'][1], 'harness') for g, _, _ in HARNESS]
    pdf_figure(FIGURES / 'paired_difference.pdf', fig, 'Router minus checkpoint decider, accuracy (percentage points)', -8, 6, 2,
               'percentage points (pass@1)')

    big = results['mbpp_plus']
    ol = results['olympiadbench']
    positives = [NAMES[g] for g in ('gsm8k', 'math500', 'mmlu_stem', 'tah2_mbpp_plus') if results[g]['diff'] > 0 and all(x > 0 for x in results[g]['seed_diff'])]
    values.update(
        avg_base=pp(avg['base']), avg_router=pp(avg['router']), avg_diff=pp(avg['diff'], 2, True), avg_diff_abs=pp(abs(avg['diff'])),
        avg_ci=f"[{pp(avg['ci'][0], 2, True)}, {pp(avg['ci'][1], 2, True)}]", avg_paper=f'{paper_avg:.2f}',
        avg_harness_base=pp(harness_avg['base']), avg_harness_router=pp(harness_avg['router']),
        math_base=pp(mathavg['base']), math_router=pp(mathavg['router']), math_diff=pp(mathavg['diff'], 2, True),
        sign_better=str(avg['better']), sign_worse=str(avg['worse']), sign_p=f"{avg['sign_p']:.2f}",
        math_better=str(mathavg['better']), math_worse=str(mathavg['worse']), math_sign_p=f"{mathavg['sign_p']:.2f}",
        holm_min=pval(min(adjusted.values())),
        seed_avg=' / '.join(pp(x, 2, True) for x in avg['seed_diff']),
        ol_diff=pp(ol['diff'], 2, True), ol_ci=f"[{pp(ol['ci'][0], 2, True)}, {pp(ol['ci'][1], 2, True)}]",
        ol_p=pval(ol['p_normal']), ol_holm=pval(ol['holm_p']), ol_seeds=' / '.join(pp(x, 1, True) for x in ol['seed_diff']),
        mbpp_h_diff=pp(big['diff'], 2, True), mbpp_h_ci=f"[{pp(big['ci'][0], 2, True)}, {pp(big['ci'][1], 2, True)}]",
        mbpp_h_seeds=' / '.join(pp(x, 1, True) for x in big['seed_diff']), mbpp_h_base=pp(big['base'], 1), avg_ci_high=pp(avg['ci'][1], 2),
        he_h_two_min=pp(min(results['humaneval_plus']['two_pass_seed']['base'])), he_h_two_max=pp(max(results['humaneval_plus']['two_pass_seed']['base'])), mbpp_h_diff_abs=pp(abs(big['diff'])), mbpp_h_router=pp(big['router'], 1),
        mbpp_h_better=str(big['better']), mbpp_h_worse=str(big['worse']),
        positives=', '.join(positives), base_math500=pp(results['math500']['base'], 1),
        math500_gap=f"{paper['scores']['math500'] - 100 * results['math500']['base']:.1f}",
        paper_math500=f"{paper['scores']['math500']:.1f}",
        math_two_range=' to '.join(f"{x:+.2f}".replace('+-', '-') for x in (min(100 * (results[g]['two_pass']['router'] - results[g]['two_pass']['base']) for g in MATH_GROUPS),
                                                                         max(100 * (results[g]['two_pass']['router'] - results[g]['two_pass']['base']) for g in MATH_GROUPS))),
        code_two_range=' to '.join(f"{x:+.2f}" for x in (min(100 * (results[g]['two_pass']['router'] - results[g]['two_pass']['base']) for g in ('tah2_humaneval_plus', 'tah2_mbpp_plus')),
                                                       max(100 * (results[g]['two_pass']['router'] - results[g]['two_pass']['base']) for g in ('tah2_humaneval_plus', 'tah2_mbpp_plus')))),
        mc_two_range=' and '.join(f"{100 * (results[g]['two_pass']['router'] - results[g]['two_pass']['base']):+.2f}" for g in ('gpqa', 'mmlu_stem')),
        bootstrap=f'{BOOTSTRAP:,}', n_main=str(len(MAIN)))
    analysis['benchmarks'] = dict(results=results, average=avg, math=mathavg, harness_average=harness_avg, paper_average=paper_avg,
                                  bootstrap=dict(resamples=BOOTSTRAP, seed=BOOTSTRAP_SEED))
    return avg, mathavg


def runtime_section(values, runs_meta):
    runs = runs_meta['runs']
    seed_hours = {}
    for r in runs.values():
        seed_hours[r['seed']] = seed_hours.get(r['seed'], 0) + r['wall_seconds'] / 3600
    t = read('runtimes.json')
    values.update(bench_hours_seed=f"{min(seed_hours.values()):.1f}–{max(seed_hours.values()):.1f} h",
                  bench_hours_total=f"{sum(seed_hours.values()):.0f} h",
                  rt_teacher=f"{t['teacher_pass_hours']:g} h", rt_collection=f"{t['collection_hours']:g} h",
                  rt_pack=f"{t['pack_minutes']:g} min", rt_train_warm=f"{t['training_decider_warm_minutes']:.0f} min",
                  rt_train_sweep=f"{t['training_sweep_hours']:g} h", rt_calibration=f"{t['calibration_minutes']:g} min",
                  bench_dates=f"{read('MANIFEST.json')['benchmark_dates_utc']['first_run_created'][:10]} to {read('MANIFEST.json')['benchmark_dates_utc']['last_run_merged'][:10]}")


# ---------------------------------------------------------------- main

def main():
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    manifest = verify()
    runs_meta = read('benchmarks/runs.json')
    assert runs_meta['seeds'] == list(SEEDS)
    samples = load_samples()
    check_runs(runs_meta, samples)
    paper = read('benchmarks/paper.json')
    results = {g: paired(samples, g) for g, _, _ in MAIN + HARNESS}
    values, analysis = {}, {}
    offline_section(values, analysis)
    export_section(values, analysis)
    threshold_section(values, analysis, runs_meta, results)
    calibration_section(values, analysis)
    benchmark_section(values, analysis, runs_meta, results, paper)
    runtime_section(values, runs_meta)
    values['data_file_count'] = str(len(manifest['files']) + 1)
    values['seeds'] = ', '.join(map(str, SEEDS))
    values['threshold_base'] = '0.85'
    values['threshold_router'] = f"{runs_meta['runs']['router_math500_seed42']['threshold']:g}"
    (TABLES / 'analysis.json').write_text(json.dumps(analysis, indent=2, sort_keys=True) + '\n')
    template = (ROOT / 'README.template.md').read_text()
    missing = set(re.findall(r'\{\{(\w+)\}\}', template)) - values.keys()
    if missing:
        raise ValueError('Unfilled template fields: ' + ', '.join(sorted(missing)))
    (ROOT / 'README.md').write_text(re.sub(r'\{\{(\w+)\}\}', lambda m: values[m[1]], template))
    print(f'Verified {len(manifest["files"])} curated data files; wrote README.md, tables and figure.')


if __name__ == '__main__':
    main()
