"""Take a strong teacher's knowledge but a sibling teacher's reasoning style: mix two teacher directories.

Qwen3-8B (a teacher outside the TaH family) puts about twice the probability of TaH+ 1.7B on "Wait" and four
times on "However", and less on "So"/"Therefore": it would hesitate and re-check where TaH-style text concludes.
A second-pass adapter distilled toward it makes the 0.6B write longer answers (more hit the token cap).

For every answer position this writes a distribution that keeps the STRONG teacher's (e.g. Qwen3-8B) relative
probabilities on all ordinary tokens but sets the probability of each discourse-marker token (the STYLE set below:
words that start a hesitation, a re-check or a conclusion) to the STYLE teacher's (e.g. TaH+ 1.7B) value; the
ordinary tokens share the remaining mass in the strong teacher's proportions. Both teachers are read from their
stored top-k (a token outside a teacher's top-k counts as probability 0). Rows are padded to a fixed width with
id 0 at probability 0. Output layout = teacher.py's (OUTPUT/teacher.json, OUTPUT/problems/ID.pt), so
`lora_second_pass.py` and `lora_rewards.py` read it unchanged.

  python -m research.bandit_router.teacher_restyle --strong RUN/teacher_qwen3_8b --style RUN/teacher --output-dir RUN/teacher_q8_restyled
"""
import argparse
import json
from pathlib import Path

import torch

from .collect_large import atomic_save
from .core import digest
from .engine_run import write_json

STYLE_WORDS = ('Wait', 'But', 'However', 'Alternatively', 'Hmm', 'Actually', 'So', 'Therefore', 'Thus', 'Hence',
               'Let', 'Now', 'Okay', 'wait', 'but', 'so')


def style_ids(tokenizer):
    ids = {}
    for word in STYLE_WORDS:
        for text in (word, ' ' + word):
            piece = tokenizer.encode(text, add_special_tokens=False)
            if len(piece) == 1:
                ids[text] = piece[0]
    return ids


def restyle(strong_ids, strong_probs, style_teacher_ids, style_teacher_probs, style):
    """[R, k_s] + [R, k_t] -> [R, k_s + |style|] ids and probabilities (rows sum to 1)."""
    rows, width = strong_ids.shape[0], strong_ids.shape[1] + len(style)
    s = torch.tensor(style, dtype=torch.long)
    in_style = torch.isin(strong_ids, s)
    ordinary = torch.where(in_style, 0., strong_probs)
    target = (style_teacher_probs[:, :, None] * (style_teacher_ids[:, :, None] == s)).sum(1)  # [R, |style|]
    target = target / style_teacher_probs.sum(-1, keepdim=True).clamp_min(1e-12)
    rest = (1 - target.sum(-1)).clamp_min(0)
    ordinary_mass = ordinary.sum(-1)
    ok = ordinary_mass > 1e-6
    ordinary = torch.where(ok[:, None], ordinary * (rest / ordinary_mass.clamp_min(1e-12))[:, None], strong_probs)
    target = torch.where(ok[:, None], target, torch.zeros_like(target))
    ids = torch.cat((torch.where(in_style & ok[:, None], 0, strong_ids), s.expand(rows, -1)), 1)
    probs = torch.cat((torch.where(in_style & ok[:, None], 0., ordinary), target), 1)
    assert ids.shape == (rows, width)
    return ids, probs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--strong', type=Path, required=True, help='teacher directory giving ordinary-token probabilities')
    p.add_argument('--style', type=Path, required=True, help='teacher directory giving style-token probabilities')
    p.add_argument('--student', default='models/TaH-plus-0.6B', help='tokenizer (defines the style token ids)')
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    from transformers import AutoTokenizer
    words = style_ids(AutoTokenizer.from_pretrained(args.student))
    style = sorted(set(words.values()))
    strong_settings = json.loads((args.strong / 'teacher.json').read_text())
    style_settings = json.loads((args.style / 'teacher.json').read_text())
    if strong_settings['reference_sha256'] != style_settings['reference_sha256']:
        raise ValueError('the two teacher directories score different reference files')
    settings = dict(teacher='restyled', strong=strong_settings, style=style_settings, style_tokens=words,
                    reference_sha256=strong_settings['reference_sha256'], row_order='reference token index',
                    method='style-token probabilities from the style teacher; ordinary tokens rescaled strong-teacher probabilities')
    root = args.output_dir
    (root / 'problems').mkdir(parents=True, exist_ok=True)
    manifest = root / 'teacher.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError(f'{manifest} has different settings; use a new output directory')
    write_json(manifest, settings)
    files = sorted((args.strong / 'problems').glob('*.pt'))
    before = after = style_teacher = 0.
    for i, path in enumerate(files):
        out = root / 'problems' / path.name
        a = torch.load(path, weights_only=True)
        b = torch.load(args.style / 'problems' / path.name, weights_only=True)
        if a['reference_tokens'] != b['reference_tokens']:
            raise ValueError(f'{path.name}: different reference lengths')
        ids, probs = restyle(a['top_ids'].long(), a['top_probs'].float(), b['top_ids'].long(), b['top_probs'].float(), style)
        s = torch.tensor(style)
        before += float((a['top_probs'].float() * torch.isin(a['top_ids'].long(), s)).sum())
        after += float((probs * torch.isin(ids, s)).sum())
        style_teacher += float((b['top_probs'].float() * torch.isin(b['top_ids'].long(), s)).sum())
        if not out.exists():
            atomic_save(dict(problem_id=a['problem_id'], reference_tokens=a['reference_tokens'], top_ids=ids.to(torch.int32),
                             top_probs=probs.half(), reference_nll=a['reference_nll'], settings_sha256=digest(settings)), out)
        if i % 1000 == 0:
            print(json.dumps(dict(done=i, of=len(files))), flush=True)
    print(json.dumps(dict(problems=len(files), style_tokens=len(style), style_mass_strong=before, style_mass_restyled=after,
                          style_mass_style_teacher=style_teacher)), flush=True)


if __name__ == '__main__':
    main()
