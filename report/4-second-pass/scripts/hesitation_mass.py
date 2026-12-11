#!/usr/bin/env python3
"""Probability mass the teachers put on hesitation words, averaged over answer positions.

For 300 problems (seed-0 shuffle of the ids of the finished-answer set of the distillation round) the script reads each
teacher's stored top-20 next-token probabilities at every position of the 0.6B model's own answer and sums the
probability of twelve hesitation tokens (Wait, But, Alternatively, Hmm, Let, However, each with and without a leading
space). A token outside a teacher's stored top-20 counts as 0. The mass on the end-of-thinking token and the
probability the teacher gives to ending the thinking where the 0.6B model did are reported as controls. Also counted: the
expected number of tokens of a few common discourse words per 300 answers (the 0.6B model's own text, and each teacher).

    .venv-tah/bin/python report/4-second-pass/scripts/hesitation_mass.py [--data-root /mnt/windows/TaH-data] [--output FILE]

CPU only, about a minute. curate.py calls compute() and stores the result as data/mechanism/hesitation_mass.json.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
WORDS = ['Wait', ' Wait', 'But', ' But', 'Alternatively', ' Alternatively', 'Hmm', ' Hmm', ' Let', 'Let',
         ' However', 'However']
COUNT_WORDS = {'Wait': ['Wait', ' Wait'], 'However': [' However'], 'So': [' So'], 'Therefore': ['Therefore', ' Therefore'],
               'But': [' But'], 'Hmm': [' Hmm']}
TEACHERS = (('teacher_1p7b', 'teacher'), ('teacher_qwen3_8b', 'teacher_qwen3_8b'), ('teacher_restyled_8b', 'teacher_q8_restyled'))
N_PROBLEMS = 300


def single_ids(tok, words):
    return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words if len(tok.encode(w, add_special_tokens=False)) == 1})


def compute(data_root):
    tok = AutoTokenizer.from_pretrained(str(REPO / 'models/TaH-plus-0.6B'))
    hesitation = single_ids(tok, WORDS)
    end = tok.convert_tokens_to_ids('</think>')
    counted = {name: single_ids(tok, words) for name, words in COUNT_WORDS.items()}
    op = Path(data_root) / 'onpolicy_r1_20261206'
    data_path = Path(data_root) / 'lora_finished_20261208' / 'data.pt'
    data = {q['id']: q for q in torch.load(data_path, weights_only=False)['problems']}
    ids = sorted(data)
    random.Random(0).shuffle(ids)
    ids = ids[:N_PROBLEMS]
    positions = sum(len(data[i]['reference']) for i in ids)
    own = {name: sum(sum(1 for x in data[i]['reference'] if x in t) for i in ids) for name, t in
           ((n, set(v)) for n, v in counted.items())}
    out = dict(problems=len(ids), answer_positions=positions, hesitation_token_ids=hesitation, end_of_thinking_id=end,
               counted_token_ids=counted, own_text_counts=own, teachers={})
    for key, directory in TEACHERS:
        mass = end_mass = at_end = at_end_n = 0.0
        expected = {name: 0.0 for name in counted}
        for pid in ids:
            ref = data[pid]['reference']
            t = torch.load(op / directory / 'problems' / f'{pid}.pt', weights_only=True)
            top_ids, top_probs = t['top_ids'].long(), t['top_probs'].float()
            assert top_ids.shape[0] == len(ref), (key, pid)
            m_h = (top_probs * torch.isin(top_ids, torch.tensor(hesitation))).sum(-1)
            m_e = (top_probs * (top_ids == end)).sum(-1)
            mass += float(m_h.sum())
            end_mass += float(m_e.sum())
            for i, x in enumerate(ref):
                if x == end:
                    at_end += float(m_e[i])
                    at_end_n += 1
            for name, tokens in counted.items():
                expected[name] += float((top_probs * torch.isin(top_ids, torch.tensor(tokens))).sum())
        out['teachers'][key] = dict(hesitation_mass=mass / positions, end_of_thinking_mass=end_mass / positions,
                                    p_end_where_model_ended=at_end / max(at_end_n, 1), end_positions=int(at_end_n),
                                    expected_counts=expected)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, default=Path('/mnt/windows/TaH-data'))
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = compute(args.data_root)
    text = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)


if __name__ == '__main__':
    main()
