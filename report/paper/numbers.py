#!/usr/bin/env python3
"""Numbers, tables and figure data of the final paper, read from the report chapters (CPU, standard library).

Every number in main.tex comes from here: `numbers.tex` defines one macro per number, `tables/*.tex` holds the
tables and `figures/*.dat` the plotted points. Sources are the chapters' curated data and generated analysis
files, so the paper changes only when a chapter does. Run from anywhere:

    python3 report/paper/numbers.py

A second run is byte-identical.
"""
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPORT = PAPER.parent
OUT_TABLES = PAPER / 'tables'
OUT_FIGURES = PAPER / 'figures'


def load(path):
    return json.loads((REPORT / path).read_text())


def pp(x, digits=1, sign=True):
    """Percentage points (or percent) from a fraction."""
    v = 100 * x
    s = f'{v:+.{digits}f}' if sign else f'{v:.{digits}f}'
    return s.replace('-', '\\textminus') if sign or v < 0 else s


def ci(c, digits=1):
    return f'[{pp(c[0], digits)}, {pp(c[1], digits)}]'


DIGITS = dict(zip('0123456789', ('Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine')))


def macro_name(key):
    """LaTeX macro names are letters only: snake_case to CamelCase, digits spelled out."""
    name = 'N' + ''.join(part[:1].upper() + part[1:] for part in key.split('_'))
    return ''.join(DIGITS.get(c, c) for c in name)


def main():
    ch1_speed = load('1-engine/data/speed.json')
    ch1_r2 = load('1-engine/data/r2_speed.json')
    ch1_r1o = load('1-engine/tables/r1o-analysis.json')
    ch2 = load('2-baseline/tables/r2-analysis.json')
    ch3 = load('3-bandit-router/tables/analysis.json')
    ch3_test = load('3-bandit-router/data/offline/test.json')
    ch4 = load('4-second-pass/tables/analysis.json')
    ch4_cap = load('4-second-pass/data/capacity.json')
    ch4_off = load('4-second-pass/data/distillation_offline.json')
    paper = load('4-second-pass/data/paper.json')
    n = {}

    # ------------------------------------------------------------------ engine (chapter 1)
    ref = ch1_speed['reference']
    fast = ch1_speed['runs']['overlap']
    n['speedup'] = f"{fast['run']['tokens_per_second'] / ref['published_tokens_per_second']:.1f}"
    n['ref_tps'] = f"{ref['published_tokens_per_second']:.0f}"
    n['eng_tps'] = f"{fast['run']['tokens_per_second']:,.0f}"
    n['eng_mem'] = f"{fast['peak_gpu_allocated_bytes'] / 2**30:.1f}"
    n['ref_mem'] = f"{ref['peak_sampled_memory_mib'] / 1024:.1f}"
    rates = [b['mean_tokens_per_second'] for b in ch1_r2['benchmarks'].values()
             if b['speed_category'] == 'reasoning' and b['mean_tokens_per_second']]
    n['long_tps_lo'], n['long_tps_hi'] = f'{min(rates):,.0f}', f'{max(rates):,.0f}'
    n['r1o'] = ch1_r1o['conclusion']

    # ------------------------------------------------------------------ baseline reproduction (chapter 2)
    rows = [('gsm8k', 'GSM8K'), ('math500', 'MATH500'), ('amc23', 'AMC23'), ('olympiadbench', 'OlympiadBench'),
            ('aime25', 'AIME25'), ('gpqa', 'GPQA-Diamond'), ('mmlu_stem', 'MMLU-STEM'),
            ('humaneval_tah2', 'HumanEval+'), ('mbpp_tah2', 'MBPP+')]
    body = []
    for key, name in rows:
        r = ch2[key]
        half = (r['ci'][1] - r['ci'][0]) / 2
        mark = '' if r['reproduced'] else '$^\\dagger$'
        body.append(f"{name}{mark} & {pp(r['mean'], 1, False)} $\\pm$ {pp(half, 1, False)} & {pp(r['paper'], 1, False)} \\\\")
    avg = ch2['average_tah2']
    half = (avg['ci'][1] - avg['ci'][0]) / 2
    body.append('\\midrule')
    body.append(f"Average & {pp(avg['mean'], 1, False)} $\\pm$ {pp(half, 1, False)} & {pp(avg['paper'], 1, False)} \\\\")
    write_table('baseline', 'lrr', 'Benchmark & Ours & Paper \\\\', body)
    n['repro_count'] = str(sum(ch2[k]['reproduced'] for k, _ in rows))
    n['repro_total'] = str(len(rows))
    n['avg_ours'], n['avg_paper'] = pp(avg['mean'], 1, False), pp(avg['paper'], 1, False)
    n['avg_ci'] = f"[{pp(avg['ci'][0], 1, False)}, {pp(avg['ci'][1], 1, False)}]"
    n['gpqa_ours'], n['gpqa_paper'] = pp(ch2['gpqa']['mean'], 1, False), pp(ch2['gpqa']['paper'], 1, False)
    n['mbpp_harness'] = pp(ch2['mbpp_harness']['mean'], 1, False)
    n['mbpp_tahtwo'] = pp(ch2['mbpp_tah2']['mean'], 1, False)
    n['mbpp_paper'] = pp(ch2['mbpp_tah2']['paper'], 1, False)

    # ------------------------------------------------------------------ router (chapter 3)
    prim = ch3['offline']['primary']
    matched = ch3_test['matched']['imitation_budget']
    base_nll = prim['baseline_nll']
    n['off_gain'] = f"{prim['relative_nll_reduction_percent']:.2f}"
    n['off_oracle'] = f"{100 * (base_nll - matched['oracle_teacher']['token_nll']) / base_nll:.2f}"
    n['off_share'] = pp(float(matched['budget']), 2, False)
    n['bandit_loss'] = f"{-ch3['offline']['ablation']['bandit']['relative_nll_reduction_percent']:.1f}"
    n['gen_share'] = pp(ch3['calibration']['thr085']['decider']['two_pass_fraction'], 2, False)
    b = ch3['benchmarks']
    av = b['average']
    n['nine_diff'], n['nine_ci'] = pp(av['diff'], 2), ci(av['ci'], 2)
    res = b['results']
    n['nine_base'], n['nine_router'] = pp(av['base'], 1, False), pp(av['router'], 1, False)
    n['nine_paper'] = f"{b['paper_average']:.1f}"  # already in percent
    n['mbpp_router'] = pp(res['mbpp_plus']['diff'], 2)
    r3 = ch3['r3']['results']
    n['rthree_old'], n['rthree_old_ci'] = pp(r3['old']['accuracy']['diff'], 2), ci(r3['old']['accuracy']['ci'], 2)
    n['rthree_new'], n['rthree_new_ci'] = pp(r3['new']['accuracy']['diff'], 2), ci(r3['new']['accuracy']['ci'], 2)
    n['rthree_all'], n['rthree_all_ci'] = pp(r3['all']['accuracy']['diff'], 2), ci(r3['all']['accuracy']['ci'], 2)
    n['rthree_cap'], n['rthree_cap_ci'] = pp(r3['all']['capped']['diff'], 2), ci(r3['all']['capped']['ci'], 2)
    mde = ch3['r3']['minimum_detectable_pp']
    n['mde_three'], n['mde_twelve'] = pp(mde['old'], 1, False), pp(mde['all'], 1, False)
    fx = ch3['fixed_depth']
    n['one_gsm'], n['one_gsm_ci'] = pp(fx['gsm8k']['always1']['diff']), ci(fx['gsm8k']['always1']['ci'])
    n['one_math'], n['one_math_ci'] = pp(fx['math500']['always1']['diff']), ci(fx['math500']['always1']['ci'])
    n['two_math'] = pp(fx['math500_first100']['always2']['accuracy'], 1, False)
    tok = ch3['second_pass']['tokens']
    n['helps_all'] = pp(tok['every_token']['helped'], 1, False)
    rules = ch3['second_pass']['sampled_rows']['rules']
    helped = [rules[k]['helped'] for k in ('decider', 'router', 'teacher_oracle')]
    n['helps_lo'], n['helps_hi'] = pp(min(helped), 0, False), pp(max(helped), 0, False)
    auth = ch3['threshold']['authors']
    authors_math = auth['correct_by_authors'] / auth['problems']
    ours_math = res['math500']['base']
    n['math_gap'] = pp(authors_math - ours_math, 1, False)
    body = [
        f"Nine benchmarks, avg.\\ (3 seeds) & {n['nine_diff']} & {n['nine_ci']} \\\\",
        f"GSM8K (3 seeds) & {n['rthree_old']} & {n['rthree_old_ci']} \\\\",
        f"GSM8K (9 new seeds) & {n['rthree_new']} & {n['rthree_new_ci']} \\\\",
        f"GSM8K (all 12 seeds) & {n['rthree_all']} & {n['rthree_all_ci']} \\\\",
        f"MATH500 (3 seeds) & {pp(res['math500']['diff'], 2)} & {ci(res['math500']['ci'], 2)} \\\\",
        '\\midrule',
        f"One pass only: GSM8K & {n['one_gsm']} & {n['one_gsm_ci']} \\\\",
        f"One pass only: MATH500 & {n['one_math']} & {n['one_math_ci']} \\\\",
    ]
    write_table('router', 'lrr', 'Comparison with the original & $\\Delta$ (pp) & 95\\% CI \\\\', body)

    # ------------------------------------------------------------------ second pass (chapter 4)
    ce = ch4['ceiling']
    body = []
    for bench, name in (('gsm8k', 'GSM8K'), ('math500', 'MATH500')):
        c = ce[bench]
        body.append(f"{name} & {pp(c['vs_original']['a'], 1, False)} & {pp(c['router'], 1, False)} & "
                    f"{pp(c['vs_original']['b'], 1, False)} & {pp(c['vs_original']['diff'])} {ci(c['vs_original']['ci'])} \\\\")
        n[f'ceil_{bench}'] = pp(c['vs_original']['diff'])
        n[f'ceil_{bench}_ci'] = ci(c['vs_original']['ci'])
        n[f'ceil_{bench}_router'] = pp(c['vs_router']['diff'])
        n[f'ceil_{bench}_agree'] = pp(c['engine']['top1_agreement'], 0, False)
    write_table('ceiling', 'lrrrr', '& Orig. & Router & Ceiling & $\\Delta$ vs orig. [CI] \\\\', body)
    n['ceil_restart_share'] = pp(ce['math500']['engine']['wasted_tokens']
                                 / (ce['math500']['engine']['wasted_tokens'] + ce['math500']['engine']['generated_tokens']), 0, False)

    ag = ch4['agreement']
    body = []
    for key, name in (('original', 'Original'), ('router', 'Router'), ('distilled_1p7b', 'Distilled (1.7B)'),
                      ('distilled_8b', 'Distilled (8B)')):
        a = ag[key]
        body.append(f"{name} & {a['second_pass_rows'] / 1000:.1f}k & {pp(a['top1_agreement_after_pass1'], 1, False)} & "
                    f"{pp(a['top1_agreement_after_pass2'], 1, False)} & {pp(a['fixed'], 1, False)} & {pp(a['broken'], 1, False)} \\\\")
    write_table('agreement', 'lrrrrr', '& Tokens & 1 pass & 2 passes & Fixed & Broken \\\\', body)
    for key in ('original', 'distilled_1p7b'):
        a = ag[key]
        short = 'orig' if key == 'original' else 'dist'
        n[f'ag_{short}_one'] = pp(a['top1_agreement_after_pass1'], 0, False)
        n[f'ag_{short}_two'] = pp(a['top1_agreement_after_pass2'], 0, False)
        n[f'ag_{short}_fixed'] = pp(a['fixed'], 0, False)
        n[f'ag_{short}_broken'] = pp(a['broken'], 0, False)
    n['ag_eight_one'] = pp(ag['distilled_8b']['top1_agreement_after_pass1'], 0, False)
    n['ag_eight_rows'] = f"{ag['distilled_8b']['second_pass_rows'] / ag['original']['second_pass_rows']:.1f}"

    pts = ch4['capacity']['points_top1']
    n['cap_train_end'] = pp(pts['end']['train_set']['top1_two_passes'], 1, False)
    n['cap_val_best'] = pp(pts['best']['validation']['top1_two_passes'], 1, False)
    n['cap_val_end'] = pp(pts['end']['validation']['top1_two_passes'], 1, False)
    n['cap_first'] = pp(pts['best']['validation']['top1_one_pass'], 1, False)
    n['cap_problems'] = '200'
    sc = sorted(ch4['capacity']['scaling'], key=lambda s: s['problems'])
    n['sc_small'], n['sc_large'] = pp(sc[0]['best'], 1, False), pp(sc[-1]['best'], 1, False)
    n['sc_gain'] = pp(sc[-1]['best'] - sc[0]['best'], 1, False)
    n['sc_ratio'] = f"{sc[-1]['problems'] / sc[0]['problems']:.0f}"
    n['sc_max_problems'] = f"{sc[-1]['problems']:,}"
    n['sc_first'] = pp(sc[0]['first_pass'], 1, False)
    # figure data: capacity curve (top-1 loss) and scaling points
    lines = ['epoch train validation']
    for e in ch4_cap['top1']['evaluations']:
        lines.append(f"{e['epoch']} {100 * e['train_set']['top1_two_passes']:.2f} {100 * e['validation']['top1_two_passes']:.2f}")
    write_dat('capacity.dat', lines)
    lines = ['problems best first']
    for s in sc:
        lines.append(f"{s['problems']} {100 * s['best']:.2f} {100 * s['first_pass']:.2f}")
    write_dat('scaling.dat', lines)

    dist = ch4['distillation']['results']
    body = []
    for key, name in (('distilled_1p7b', 'TaH+ 1.7B'), ('distilled_8b', 'Qwen3-8B'), ('restyled_8b', 'Restyled 8B$^\\ast$')):
        d = dist[key]
        o = ch4_off[key]
        before, after = o['evaluations'][0]['validation']['teacher_ce_two_passes'], o['best_validation']['teacher_ce_two_passes']
        body.append(f"{name} & {before:.2f}$\\to${after:.2f} & {pp(d['gsm8k']['accuracy']['diff'])} & "
                    f"{pp(d['gsm8k']['capped']['diff'])} & {pp(d['math500']['accuracy']['diff'])} & "
                    f"{pp(d['math500']['capped']['diff'])} \\\\")
    write_table('distill', 'lrrrrr', 'Teacher & CE & \\multicolumn{2}{c}{GSM8K $\\Delta$} & \\multicolumn{2}{c}{MATH500 $\\Delta$} \\\\\n'
                '& & Acc. & Capped & Acc. & Capped \\\\', body)
    d8 = dist['distilled_8b']
    n['dist_cap_gsm'] = pp(d8['gsm8k']['capped']['diff'])
    n['dist_cap_gsm_ci'] = ci(d8['gsm8k']['capped']['ci'])
    n['dist_ce_before'] = f"{d8['offline']['ce_before']:.2f}"
    n['dist_ce_after'] = f"{d8['offline']['ce_after']:.2f}"
    n['dist_help_before'] = pp(d8['offline']['helps_before'], 0, False)
    n['dist_help_after'] = pp(d8['offline']['helps_after'], 0, False)
    n['dist_capped_orig'] = pp(d8['gsm8k']['capped']['a'], 0, False)
    n['dist_capped_eight'] = pp(d8['gsm8k']['capped']['b'], 0, False)
    n['rest_cap_gsm'] = pp(dist['restyled_8b']['gsm8k']['capped']['diff'])
    hes = ch4['distillation']['hesitation']
    n['hes_small'] = pp(hes['teacher_1p7b']['hesitation_mass'], 2, False)
    n['hes_large'] = pp(hes['teacher_qwen3_8b']['hesitation_mass'], 2, False)
    n['wait_small'] = f"{hes['teacher_1p7b']['expected_counts']['Wait']:,.0f}"
    n['wait_large'] = f"{hes['teacher_qwen3_8b']['expected_counts']['Wait']:,.0f}"

    tc = ch4['token_cap']
    n['cap_gain_gsm'] = pp(tc['gsm8k']['original_16k']['vs_standard']['diff'])
    n['cap_gain_math'] = pp(tc['math500']['original_16k']['vs_standard']['diff'])
    n['cap_gain_gsm_ci'] = ci(tc['gsm8k']['original_16k']['vs_standard']['ci'])
    n['cap_gain_math_ci'] = ci(tc['math500']['original_16k']['vs_standard']['ci'])

    for bench, short in (('gsm8k', 'gsm'), ('math500', 'math')):
        n[f'capped_std_{short}'] = pp(tc[bench]['original']['capped'], 0, False)
        n[f'capped_long_{short}'] = pp(tc[bench]['original_16k']['capped'], 0, False)

    rt = ch4['retraining']
    for key in ('onpolicy', 'rl'):
        for bench in ('gsm8k', 'math500'):
            r = rt['results'][key][bench]['accuracy']
            n[f'{key}_{bench}'], n[f'{key}_{bench}_ci'] = pp(r['diff']), ci(r['ci'])
    rl = rt['rl']
    n['rl_step_min'] = f"{rl['seconds_per_step'] / 60:.0f}"
    n['rl_gen_share'] = pp(rl['generate_seconds'] / rl['seconds_per_step'], 0, False)
    n['rl_hours'] = f"{rl['hours']:.1f}"
    n['rl_answers'] = str(rl['answers_per_step'])
    n['rl_tokens'] = f"{rl['mean_tokens']:,.0f}"

    n['paper_std'] = f"{paper['standard_depth1']:.1f}"
    n['paper_two'] = f"{paper['tah_plus_depth2']:.1f}"
    n['paper_one'] = f"{paper['tah_plus_depth1_at_inference']:.1f}"
    n['paper_inf'] = f"{paper['tah_plus_depth2'] - paper['tah_plus_depth1_at_inference']:.1f}"
    n['paper_total'] = f"{paper['tah_plus_depth2'] - paper['standard_depth1']:.1f}"

    lines = ['% Generated by numbers.py; do not edit.']
    for key in sorted(n):
        lines.append(f'\\newcommand{{\\{macro_name(key)}}}{{{n[key]}}}')
    (PAPER / 'numbers.tex').write_text('\n'.join(lines) + '\n')
    print(f'Wrote numbers.tex ({len(n)} macros), {len(list(OUT_TABLES.glob("*.tex")))} tables, figure data.')


def write_table(name, align, header, body):
    OUT_TABLES.mkdir(exist_ok=True)
    text = ['% Generated by numbers.py; do not edit.', f'\\begin{{tabular}}{{{align}}}', '\\toprule', header, '\\midrule']
    text += body + ['\\bottomrule', '\\end{tabular}']
    (OUT_TABLES / f'{name}.tex').write_text('\n'.join(text) + '\n')


def write_dat(name, lines):
    OUT_FIGURES.mkdir(exist_ok=True)
    (OUT_FIGURES / name).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
