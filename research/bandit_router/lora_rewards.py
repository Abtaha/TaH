"""Alternating round, step 2: recompute a packed collection's second-pass rewards under a new LoRA adapter.

After `lora_second_pass.py` changes the second-pass adapter, the router's training targets (the losses of
one vs two passes per token) are stale; its inputs are not, because they come from the first pass, which
the adapter does not touch. This writes a copy of a pack_v2 directory whose feature columns are links to
the original files and whose reward columns are recomputed with the adapter, so `train_v2` can retrain the
router on what the new second pass is worth.

For every answer token of every problem, both actions under the frozen decision history (the collection's
`imitation_history_depths`), as the collector defines them: pass 1 as recorded; a second pass at that token
that attends to first-pass K/V of all positions up to it, to the history's second-pass K/V of earlier
positions and to its own. All tokens' counterfactual second passes run in one masked forward alongside the
history's second passes (they see only themselves among the counterfactual rows). Recomputed columns, as in
`engine_batch_v2._compute` but on the reference teacher-forcing path: rows and tokens `action_losses`
(cross-entropy of the answer token after one and two passes) and the scalars entropy_1, top1..5_prob_1,
entropy_2, top1_prob_2, kl_2_from_1, kl_1_from_2, teacher_loss_1, teacher_loss_2, teacher_topk_mass.
decider_probability and decider_logit are kept (first pass only).

  python -m research.bandit_router.lora_rewards --packed RUN/packed --data DATA.pt --teacher-dir RUN/teacher \
      --model MODEL_WITH_ADAPTER --output-dir OUT
`--check N` instead recomputes the first N validation problems with MODEL and reports the difference from
the stored columns (run with the collection's own checkpoint: differences are numerics only).
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data_v2 import Part

RECOMPUTED = ('entropy_1', 'top1_prob_1', 'top2_prob_1', 'top3_prob_1', 'top4_prob_1', 'top5_prob_1',
              'entropy_2', 'top1_prob_2', 'kl_2_from_1', 'kl_1_from_2', 'teacher_loss_1', 'teacher_loss_2',
              'teacher_topk_mass')


def all_actions(model, prompt, reference, depths, teacher_ids, teacher_probs, chunk=512):
    """[R, 2] answer-token losses and {scalar: [R]} for both actions at every answer token."""
    device, dtype = model.device, model.dtype
    layers = model.model.layers
    ids = torch.tensor(prompt + reference, dtype=torch.long, device=device)
    history = torch.tensor(depths + [1], dtype=torch.long, device=device)
    length, first = len(ids), len(prompt) - 1
    answer = torch.arange(first, first + len(reference), device=device)  # positions predicting answer tokens
    targets = torch.tensor(reference, dtype=torch.long, device=device)
    positions = torch.arange(length, device=device)
    active = (history >= 2).nonzero().squeeze(1)
    neg = torch.finfo(dtype).min
    with torch.no_grad():
        x = model.model.embed_tokens(ids, False).unsqueeze(0)
        allowed = positions[None, :] <= positions[:, None]
        mask = torch.full(allowed.shape, neg, dtype=dtype, device=device).masked_fill_(allowed, 0.)[None, None]
        cos, sin = model.model.rotary_emb(x, positions)
        histories = [[] for _ in layers]
        for layer, h in zip(layers, histories):
            x = layer(x, cos, sin, h, mask, False)
        x = model.model.norm(x)[0]
        del mask
        queries = torch.cat((active, answer))
        a, r = len(active), len(answer)
        h1 = x[queries]
        logits1_q = model.lm_head(h1, False)
        values, indices = logits1_q.topk(min(model.input_topk, logits1_q.shape[-1]), dim=-1)
        x2 = (values.softmax(-1)[..., None] * model.model.embed_tokens.weight[indices]).sum(-2).to(dtype)[None]
        del values, indices
        qpos = positions[queries]
        # keys: pass-1 [L] | history second passes [A] | counterfactual second passes [R]
        allowed = torch.zeros(a + r, length + a + r, dtype=torch.bool, device=device)
        allowed[:, :length] = positions[None, :] <= qpos[:, None]
        apos = positions[active]
        allowed[:a, length:length + a] = apos[None, :] <= apos[:, None]
        allowed[a:, length:length + a] = apos[None, :] < answer[:, None]
        allowed[a + torch.arange(r, device=device), length + a + torch.arange(r, device=device)] = True
        mask = torch.full(allowed.shape, neg, dtype=dtype, device=device).masked_fill_(allowed, 0.)[None, None]
        cos, sin = model.model.rotary_emb(x2, qpos)
        for layer, h in zip(layers, histories):
            x2 = layer(x2, cos, sin, list(h), mask, True)
        x2 = model.model.norm(x2)[0, a:]
        del mask, histories
        losses, scalars = [], {k: [] for k in RECOMPUTED}
        for s in range(0, r, chunk):
            l1 = logits1_q[a + s:a + s + chunk]
            combined = (l1 + model.lm_head(x2[s:s + chunk], True)).float()
            logp1, logp2 = F.log_softmax(l1.float(), -1), F.log_softmax(combined, -1)
            p1, p2 = logp1.exp(), logp2.exp()
            t = targets[s:s + chunk]
            losses.append(torch.stack((F.cross_entropy(l1.float(), t, reduction='none'),
                                       F.cross_entropy(combined, t, reduction='none')), 1))
            top5 = p1.topk(5, dim=-1).values
            tid = teacher_ids[s:s + chunk].to(device)
            tp = teacher_probs[s:s + chunk].to(device)
            mass = tp.sum(-1)
            q = tp / mass.clamp_min(1e-12)[:, None]
            values = dict(entropy_1=-(p1 * logp1).sum(-1), entropy_2=-(p2 * logp2).sum(-1),
                          top1_prob_2=p2.max(-1).values, kl_2_from_1=(p2 * (logp2 - logp1)).sum(-1),
                          kl_1_from_2=(p1 * (logp1 - logp2)).sum(-1),
                          teacher_loss_1=-(q * logp1.gather(-1, tid)).sum(-1),
                          teacher_loss_2=-(q * logp2.gather(-1, tid)).sum(-1), teacher_topk_mass=mass)
            for k in range(5):
                values[f'top{k + 1}_prob_1'] = top5[:, k]
            for k in RECOMPUTED:
                scalars[k].append(values[k].cpu())
    return torch.cat(losses).cpu(), {k: torch.cat(v) for k, v in scalars.items()}


def load_teacher(teacher_dir, problem_id):
    t = torch.load(Path(teacher_dir) / 'problems' / f'{problem_id}.pt', map_location='cpu', weights_only=True)
    return t['top_ids'].long(), t['top_probs'].float()


def part_offsets(part):
    tokens = np.cumsum([0] + [p['reference_tokens'] for p in part.problems])
    rows = np.cumsum([0] + [p['rows'] for p in part.problems])
    return tokens, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--packed', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True, help='lora_second_pass.py data output (tokens, depths)')
    p.add_argument('--teacher-dir', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True, help='checkpoint with the adapter to score')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--check', type=int, help='compare N validation problems with the stored columns instead')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    from tah.engine.model import EagerTaHModel
    model = EagerTaHModel.from_pretrained(str(args.model), device=args.device).eval().requires_grad_(False)
    problems = {q['id']: q for q in torch.load(args.data, weights_only=False)['problems']}
    manifest = json.loads((args.packed / 'packed.json').read_text())
    index = {n: i for i, n in enumerate(manifest['metadata']['token_scalars'])}
    if args.check:
        part = Part(args.packed, 'validation')
        token_off, _ = part_offsets(part)
        diffs = {k: [] for k in ('loss_1', 'loss_2') + RECOMPUTED}
        for j, info in enumerate(part.problems[:args.check]):
            q = problems[info['id']]
            losses, scalars = all_actions(model, q['prompt'], q['reference'], q['depths'], *load_teacher(args.teacher_dir, q['id']))
            stored_l = part.token_field('action_losses', token_off[j], token_off[j + 1])
            stored_s = part.token_field('scalars', token_off[j], token_off[j + 1])
            diffs['loss_1'].append((losses[:, 0] - stored_l[:, 0]).abs())
            diffs['loss_2'].append((losses[:, 1] - stored_l[:, 1]).abs())
            for k in RECOMPUTED:
                diffs[k].append((scalars[k] - stored_s[:, index[k]]).abs())
        print(json.dumps({k: dict(mean=float(torch.cat(v).mean()), max=float(torch.cat(v).max())) for k, v in diffs.items()}, indent=1))
        return
    out = args.output_dir
    work = out.with_name(out.name + '.tmp')
    if work.exists():
        shutil.rmtree(work)
    start = time.time()
    for name in manifest['parts']:
        part = Part(args.packed, name)
        for kind in ('rows', 'tokens'):
            (work / name / kind).mkdir(parents=True)
            for f in (args.packed / name / kind).iterdir():
                if f.name in ('action_losses.bin', 'scalars.bin'):
                    shutil.copy(f, work / name / kind / f.name)
                else:
                    os.symlink(f.resolve(), work / name / kind / f.name)
        maps = {}
        for kind in ('rows', 'tokens'):
            fields = part.info['row_fields' if kind == 'rows' else 'token_fields']
            for field in ('action_losses', 'scalars'):
                spec = fields[field]
                maps[kind, field] = np.memmap(work / name / kind / f'{field}.bin', dtype=np.dtype(spec['dtype']),
                                              mode='r+', shape=tuple(spec['shape']))
        token_off, _ = part_offsets(part)
        columns = [index[k] for k in RECOMPUTED]
        # Token columns are stored problem by problem; sampled rows may be shuffled across problems
        # (pack_v2 `shuffled_rows`), so a problem's rows are found by their `problem` field.
        row_problem = part.row_field('problem').long().numpy()
        row_reference = part.row_field('reference_index').long().numpy()
        row_order = np.argsort(row_problem, kind='stable')
        row_start = np.concatenate(([0], np.cumsum(np.bincount(row_problem, minlength=len(part.problems)))))
        for j, info in enumerate(part.problems):
            q = problems[info['id']]
            losses, scalars = all_actions(model, q['prompt'], q['reference'], q['depths'], *load_teacher(args.teacher_dir, q['id']))
            block = np.stack([scalars[k].numpy() for k in RECOMPUTED], 1)
            t0, t1 = token_off[j], token_off[j + 1]
            maps['tokens', 'action_losses'][t0:t1] = losses.numpy()
            maps['tokens', 'scalars'][t0:t1, columns] = block
            rows = row_order[row_start[j]:row_start[j + 1]]
            if len(rows) != info['rows'] or len(losses) != info['reference_tokens']:
                raise ValueError(f"layout mismatch for {info['id']}")
            ref_index = row_reference[rows]
            maps['rows', 'action_losses'][rows] = losses.numpy()[ref_index]
            rows_scalars = np.array(maps['rows', 'scalars'][rows])
            rows_scalars[:, columns] = block[ref_index]
            maps['rows', 'scalars'][rows] = rows_scalars
            if j % 200 == 0:
                print(json.dumps(dict(part=name, done=j, of=len(part.problems), seconds=round(time.time() - start))), flush=True)
        for m in maps.values():
            m.flush()
    manifest['rewards_recomputed'] = dict(model=str(args.model), source=str(args.packed), columns=['action_losses', *RECOMPUTED],
                                          path='reference teacher-forcing forward (lora_rewards.py)')
    (work / 'packed.json').write_text(json.dumps(manifest, indent=2))
    work.rename(out)
    print(json.dumps(dict(output=str(out), seconds=round(time.time() - start))))


if __name__ == '__main__':
    main()
