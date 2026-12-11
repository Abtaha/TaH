"""Fine-tune the second-pass LoRA toward the 1.7B teacher on the tokens the router sends to a second pass.

Rationale (report chapter 3): a second pass helps only ~62% of the tokens any rule picks, even an
oracle's; the pass itself is the bottleneck. In TaH+ the LoRA adapter is active only in the second
pass, and first passes attend only to first-pass K/V, so changing the adapter leaves every first-pass
state, and with it the router's inputs and decisions, unchanged on a fixed text. Only the outputs of
second-pass tokens (and the second-pass K/V later second-pass tokens read) change.

Data: an on-policy collection (`onpolicy/run_onpolicy.sh`): the router's own answers, its depth
decisions (`imitation_history_depths`) and the teacher's top-20 next-token distribution per answer
token (teacher.py). Train/validation split: `problem_split(records, 42, 0.1)`, the split of the
router training on the same collection.

Forward (mirrors `EagerTaHModel.forward` with `iter_count_labels`): pass 1 over prompt + answer
without gradients (adapter off); pass 2 for the positions with depth 2 with the adapter on and
gradients, attending to first-pass K/V of all earlier positions and second-pass K/V of earlier
second-pass positions; final logits = pass-1 logits + pass-2 logits (additive, bfloat16). Loss at
second-pass answer positions: cross-entropy to the teacher's top-20 distribution (renormalised).
Adam on float32 master copies of the adapter (lora_A, lora_B), copied into the bfloat16 modules.

Validation metrics at second-pass answer positions: teacher cross-entropy after one pass and after
two passes, the share where the second pass lowers it ("helps"), and top-1 agreement with the
teacher's top-1 after one and two passes.

  python -m research.bandit_router.lora_second_pass data --run-dir RUN --output DATA.pt [--finished-only]
  python -m research.bandit_router.lora_second_pass train --data DATA.pt --teacher-dir RUN/teacher --output-dir OUT
  python -m research.bandit_router.lora_second_pass export --adapter OUT/adapter_best.pt --output-dir MODEL
"""
import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .core import problem_split
from .engine_run import shard_path
from .run import load_references


def data_command(args):
    records = load_references(args.run_dir / 'references.jsonl')
    _, validation = problem_split(records, 42, 0.1)
    problems = []
    for record, is_validation in zip(records, validation.tolist()):
        if args.finished_only and record.get('finish_reason') != 'eos':
            continue  # answers cut at the token limit are mostly loops; the split above still uses every record
        path = shard_path(args.run_dir, record['id'])
        problem = torch.load(path, map_location='cpu', weights_only=True)['problem']
        if problem['id'] != record['id']:
            raise ValueError(f'shard {path} holds {problem["id"]}')
        problems.append(dict(id=record['id'], validation=bool(is_validation), prompt=problem['prompt_token_ids'],
                             reference=problem['reference_token_ids'], depths=problem['imitation_history_depths']))
    torch.save(dict(run_dir=str(args.run_dir), problems=problems), args.output)
    print(json.dumps(dict(problems=len(problems), validation=sum(p['validation'] for p in problems))))


def adapter_modules(model):
    return {name: m for name, m in model.named_modules() if getattr(m, 'lora_A', None) is not None}


def two_pass(model, ids, depths, grad):
    """Pass-1 logits and final (pass-1 + pass-2) logits at the depth-2 positions, and those positions."""
    device, dtype = model.device, model.dtype
    layers = model.model.layers
    length = len(ids)
    positions = torch.arange(length, device=device)
    active = (depths >= 2).nonzero().squeeze(1)
    with torch.no_grad():
        x = model.model.embed_tokens(ids, False).unsqueeze(0)
        allowed = positions[None, :] <= positions[:, None]
        mask = torch.full(allowed.shape, torch.finfo(dtype).min, dtype=dtype, device=device).masked_fill_(allowed, 0.)[None, None]
        cos, sin = model.model.rotary_emb(x, positions)
        histories = [[] for _ in layers]
        for layer, history in zip(layers, histories):
            x = layer(x, cos, sin, history, mask, False)
        x = model.model.norm(x)
        first = model.lm_head(x[:, active], False)[0]
        values, indices = first.topk(min(model.input_topk, first.shape[-1]), dim=-1)
        x2 = (values.softmax(-1)[..., None] * model.model.embed_tokens.weight[indices]).sum(-2).to(dtype)[None]
        del x, mask
    with torch.set_grad_enabled(grad):
        pos2 = positions[active]
        allowed = torch.cat((positions, pos2))[None, :] <= pos2[:, None]
        mask = torch.full(allowed.shape, torch.finfo(dtype).min, dtype=dtype, device=device).masked_fill_(allowed, 0.)[None, None]
        cos, sin = model.model.rotary_emb(x2, pos2)
        for layer, history in zip(layers, histories):
            x2 = layer(x2, cos, sin, list(history), mask, True)
        x2 = model.model.norm(x2)
        final = first + model.lm_head(x2, True)[0]
    return first, final, active


def teacher_targets(teacher_dir, problem, active, device):
    """Teacher top-20 (ids, renormalised probabilities) for depth-2 answer positions, and their mask."""
    t = torch.load(teacher_dir / 'problems' / f"{problem['id']}.pt", map_location='cpu', weights_only=True)
    first = len(problem['prompt']) - 1
    index = active.cpu() - first
    keep = (index >= 0) & (index < t['top_ids'].shape[0])
    ids = t['top_ids'][index[keep]].long().to(device)
    probs = t['top_probs'][index[keep]].float().to(device)
    return ids, probs / probs.sum(-1, keepdim=True), keep.to(device)


def cross_entropy(logits, ids, probs):
    return -(probs * logits.float().log_softmax(-1).gather(-1, ids)).sum(-1)


def evaluate(model, problems, teacher_dir, limit=None):
    sums = dict(positions=0, ce_one=0., ce_two=0., helps=0, top1_one=0, top1_two=0)
    for problem in problems[:limit]:
        ids, depths = problem_tensors(problem, model.device)
        first, final, active = two_pass(model, ids, depths, grad=False)
        t_ids, t_probs, keep = teacher_targets(teacher_dir, problem, active, model.device)
        if not len(t_ids):
            continue
        one, two = cross_entropy(first[keep], t_ids, t_probs), cross_entropy(final[keep], t_ids, t_probs)
        sums['positions'] += len(one)
        sums['ce_one'] += float(one.sum())
        sums['ce_two'] += float(two.sum())
        sums['helps'] += int((two < one).sum())
        sums['top1_one'] += int((first[keep].argmax(-1) == t_ids[:, 0]).sum())
        sums['top1_two'] += int((final[keep].argmax(-1) == t_ids[:, 0]).sum())
    n = max(1, sums['positions'])
    return dict(positions=sums['positions'], teacher_ce_one_pass=sums['ce_one'] / n, teacher_ce_two_passes=sums['ce_two'] / n,
                second_pass_helps=sums['helps'] / n, top1_one_pass=sums['top1_one'] / n, top1_two_passes=sums['top1_two'] / n)


def problem_tensors(problem, device):
    ids = torch.tensor(problem['prompt'] + problem['reference'], dtype=torch.long, device=device)
    depths = torch.tensor(problem['depths'] + [1], dtype=torch.long, device=device)  # the last token decides nothing
    if len(depths) != len(ids):
        raise ValueError(f"depths do not align for {problem['id']}: {len(depths)} vs {len(ids)}")
    return ids, depths


def train_command(args):
    from tah.engine.model import EagerTaHModel
    torch.manual_seed(args.seed)
    model = EagerTaHModel.from_pretrained(str(args.model), device='cuda').eval()
    model.requires_grad_(False)
    modules = adapter_modules(model)
    params = [p for m in modules.values() for p in (m.lora_A, m.lora_B)]
    for p in params:
        p.requires_grad_(True)
    masters = [p.detach().float().clone().requires_grad_(True) for p in params]
    optimizer = torch.optim.Adam(masters, lr=args.lr)
    data = torch.load(args.data, weights_only=False)
    train = [p for p in data['problems'] if not p['validation']]
    validation = [p for p in data['problems'] if p['validation']]
    random.Random(args.seed).shuffle(train)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = (args.output_dir / 'log.jsonl').open('a')

    def record(entry):
        log.write(json.dumps(entry) + '\n')
        log.flush()
        print(json.dumps(entry), flush=True)

    def save(name):
        torch.save({n: (m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone()) for n, m in modules.items()},
                   args.output_dir / name)

    (args.output_dir / 'settings.json').write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'func'}
        | dict(train_problems=len(train), validation_problems=len(validation), adapter_tensors=len(params)), indent=2))
    start = time.time()
    best = evaluate(model, validation, args.teacher_dir, args.validation_limit)
    record(dict(epoch=0, step=0, validation=best, seconds=round(time.time() - start)))
    save('adapter_best.pt')
    step, running, count = 0, 0., 0
    for epoch in range(1, args.epochs + 1):
        for i, problem in enumerate(train):
            ids, depths = problem_tensors(problem, model.device)
            first, final, active = two_pass(model, ids, depths, grad=True)
            t_ids, t_probs, keep = teacher_targets(args.teacher_dir, problem, active, model.device)
            if len(t_ids):
                loss = cross_entropy(final[keep], t_ids, t_probs).sum() / args.positions_per_step
                loss.backward()
                running += float(loss) * args.positions_per_step
                count += len(t_ids)
            if count >= args.positions_per_step or i == len(train) - 1:
                for p, m in zip(params, masters):
                    m.grad = None if p.grad is None else p.grad.float()
                    p.grad = None
                torch.nn.utils.clip_grad_norm_(masters, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p, m in zip(params, masters):
                        p.copy_(m.to(p.dtype))
                step += 1
                if step % args.log_every == 0:
                    record(dict(epoch=epoch, step=step, problems=i + 1, train_teacher_ce=running / max(1, count),
                                seconds=round(time.time() - start)))
                running, count = 0., 0
        current = evaluate(model, validation, args.teacher_dir, args.validation_limit)
        improved = current['teacher_ce_two_passes'] < best['teacher_ce_two_passes']
        record(dict(epoch=epoch, step=step, validation=current, best=improved, seconds=round(time.time() - start)))
        save(f'adapter_epoch{epoch}.pt')
        if improved:
            best = current
            save('adapter_best.pt')
    (args.output_dir / 'summary.json').write_text(json.dumps(dict(best_validation=best, seconds=time.time() - start), indent=2))


def export_command(args):
    from safetensors.torch import save_file
    adapter = torch.load(args.adapter, map_location='cpu', weights_only=True)
    work = args.output_dir.with_name(args.output_dir.name + '.tmp')
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for item in args.base_model.iterdir():
        if item.name != 'lora':
            os.symlink(item.resolve(), work / item.name)
    (work / 'lora').mkdir()
    source = (args.base_model / 'lora').resolve()
    shutil.copy(source / 'adapter_config.json', work / 'lora' / 'adapter_config.json')
    tensors = {}
    for name, (a, b) in adapter.items():
        tensors[f'base_model.model.{name}.lora_A.weight'] = a.to(torch.bfloat16).contiguous()
        tensors[f'base_model.model.{name}.lora_B.weight'] = b.to(torch.bfloat16).contiguous()
    save_file(tensors, work / 'lora' / 'adapter_model.safetensors')
    (work / 'lora_export.json').write_text(json.dumps(dict(adapter=str(args.adapter), base_model=str(args.base_model),
                                                           tensors=len(tensors)), indent=2))
    work.rename(args.output_dir)
    print(f'exported {args.output_dir} ({len(tensors)} adapter tensors)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    d = sub.add_parser('data')
    d.add_argument('--run-dir', type=Path, required=True, help='on-policy collection (references.jsonl, shards/)')
    d.add_argument('--output', type=Path, required=True)
    d.add_argument('--finished-only', action='store_true',
                   help='keep only answers that ended on their own (finish_reason eos), not ones cut at the token limit')
    d.set_defaults(func=data_command)
    t = sub.add_parser('train')
    t.add_argument('--data', type=Path, required=True)
    t.add_argument('--teacher-dir', type=Path, required=True)
    t.add_argument('--model', type=Path, default=Path('models/TaH-plus-0.6B-bandit-v2'))
    t.add_argument('--output-dir', type=Path, required=True)
    t.add_argument('--epochs', type=int, default=2)
    t.add_argument('--lr', type=float, default=5e-5)
    t.add_argument('--positions-per-step', type=int, default=2048, help='second-pass positions per optimizer step')
    t.add_argument('--max-grad-norm', type=float, default=1.0)
    t.add_argument('--validation-limit', type=int, default=None, help='first N validation problems only')
    t.add_argument('--log-every', type=int, default=20)
    t.add_argument('--seed', type=int, default=42)
    t.set_defaults(func=train_command)
    e = sub.add_parser('export')
    e.add_argument('--adapter', type=Path, required=True)
    e.add_argument('--base-model', type=Path, default=Path('models/TaH-plus-0.6B-bandit-v2'))
    e.add_argument('--output-dir', type=Path, required=True)
    e.set_defaults(func=export_command)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
