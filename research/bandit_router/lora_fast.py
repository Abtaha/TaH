"""Faster second-pass LoRA training: packed problems, causal flash attention, no host syncs in the loop.

Same model, objective, optimizer and data format as `lora_second_pass.py train` (with
`--train-problems`); only the execution changes:
- teacher targets are read once into RAM and cut to the depth-2 positions (the old loop read one file per problem
  from disk every step, and synchronised with the GPU to find the positions);
- several problems are packed into one sequence of up to `--pack-tokens` tokens; linear layers run on the pack,
  attention per problem (first pass: causal, no explicit mask, so PyTorch can pick its flash kernel);
- a background thread builds the next pack in pinned memory while the GPU works; losses are summed on the GPU
  and read only when logged;
- fused Adam on the fp32 master copies.
The first pass does not depend on the adapter, so it runs without gradients, as in the old `two_pass`.

  python -m research.bandit_router.lora_fast parity --data DATA.pt --teacher-dir T --model M [--problems 20]
      compares logits and adapter gradients with lora_second_pass.two_pass (must agree to bfloat16 precision)
  python -m research.bandit_router.lora_fast train --data DATA.pt --teacher-dir T --model M --output-dir OUT
      [--loss topk|top1] [--train-problems N] [--eval-train] [--epochs --lr --positions-per-step --pack-tokens]
Writes OUT/log.jsonl, settings.json, adapter_epoch*.pt, adapter_best.pt, summary.json in the format of
`lora_second_pass.py train`, so `lora_second_pass.py export` packages the adapter.
"""
import argparse
import json
import queue
import random
import threading
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from research.bandit_router.lora_second_pass import adapter_modules, cross_entropy


# ----------------------------------------------------------------------------------------------- data in RAM

def load_items(problems, teacher_dir):
    """Per problem: token ids, depth-2 positions (all, incl. prompt) and teacher targets at the scored ones."""
    items = []
    for problem in problems:
        ids = torch.tensor(problem['prompt'] + problem['reference'], dtype=torch.long)
        depths = torch.tensor(problem['depths'] + [1], dtype=torch.long)
        if len(depths) != len(ids):
            raise ValueError(f"depths do not align for {problem['id']}")
        active = (depths >= 2).nonzero().squeeze(1)
        t = torch.load(teacher_dir / 'problems' / f"{problem['id']}.pt", map_location='cpu', weights_only=True)
        index = active - (len(problem['prompt']) - 1)
        keep = (index >= 0) & (index < t['top_ids'].shape[0])
        probs = t['top_probs'][index[keep]].float()
        items.append(dict(id=problem['id'], ids=ids, active=active, keep=keep.nonzero().squeeze(1),
                          t_ids=t['top_ids'][index[keep]].long(), t_probs=probs / probs.sum(-1, keepdim=True)))
    return items


def make_packs(items, pack_tokens):
    packs, current, size = [], [], 0
    for item in items:
        if current and size + len(item['ids']) > pack_tokens:
            packs.append(current)
            current, size = [], 0
        current.append(item)
        size += len(item['ids'])
    return packs + ([current] if current else [])


def collate(pack):
    """One pack as pinned CPU tensors: tokens, positions, segment bounds, active rows and scored targets."""
    ids, positions, active, keep, t_ids, t_probs, bounds, active_bounds = [], [], [], [], [], [], [0], [0]
    offset = n_active = 0
    for item in pack:
        n = len(item['ids'])
        ids.append(item['ids'])
        positions.append(torch.arange(n))
        active.append(item['active'] + offset)
        keep.append(item['keep'] + n_active)
        t_ids.append(item['t_ids'])
        t_probs.append(item['t_probs'])
        offset += n
        n_active += len(item['active'])
        bounds.append(offset)
        active_bounds.append(n_active)
    out = dict(ids=torch.cat(ids), positions=torch.cat(positions), active=torch.cat(active), keep=torch.cat(keep),
               t_ids=torch.cat(t_ids), t_probs=torch.cat(t_probs))
    out = {k: v.pin_memory() for k, v in out.items()}
    out['bounds'], out['active_bounds'], out['scored'] = bounds, active_bounds, len(out['keep'])
    out['last_active'] = [int(item['active'][-1]) if len(item['active']) else -1 for item in pack]
    return out


def prefetch(packs, depth=2):
    """Yields collated packs; a thread builds the next ones while the caller uses the GPU."""
    q = queue.Queue(depth)

    def work():
        for pack in packs:
            q.put(collate(pack))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (batch := q.get()) is not None:
        yield batch


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


# ------------------------------------------------------------------------------------------- packed two-pass

def packed_two_pass(model, batch, grad):
    """lora_second_pass.two_pass for a pack: pass-1 and final logits at all depth-2 rows of the pack."""
    dtype = model.dtype
    layers = model.model.layers
    ids, positions, active = batch['ids'], batch['positions'], batch['active']
    bounds, abounds = batch['bounds'], batch['active_bounds']
    segments = range(len(bounds) - 1)
    histories = []
    with torch.no_grad():
        x = model.model.embed_tokens(ids, False).unsqueeze(0)
        cos, sin = model.model.rotary_emb(x, positions)
        for layer in layers:
            attn = layer.self_attn
            q, k, v = attn.project(layer.input_layernorm(x), cos, sin, False)
            histories.append((k, v))
            out = torch.cat([F.scaled_dot_product_attention(
                q[:, :, bounds[s]:bounds[s + 1]], k[:, :, bounds[s]:bounds[s + 1]], v[:, :, bounds[s]:bounds[s + 1]],
                is_causal=True, enable_gqa=True, scale=attn.head_dim ** -0.5) for s in segments], dim=2)
            x = x + attn.o_proj(out.transpose(1, 2).reshape(1, x.shape[1], -1), False)
            x = x + layer.mlp(layer.post_attention_layernorm(x), False)
        x = model.model.norm(x)
        first = model.lm_head(x[:, active], False)[0]
        values, indices = first.topk(min(model.input_topk, first.shape[-1]), dim=-1)
        x2 = (values.softmax(-1)[..., None] * model.model.embed_tokens.weight[indices]).sum(-2).to(dtype)[None]
        del x
        # pass-2 row (segment s, position p) sees pass-1 keys of s at <= p and pass-2 keys of s at <= p;
        # per segment, so neither the masked-out keys of other problems nor the constant pass-1 K/V cost gradients
        pos2 = positions[active]
        live = [s for s in segments if abounds[s + 1] > abounds[s]]
        masks = []
        for s in live:
            p2 = pos2[abounds[s]:abounds[s + 1]]
            span = int(batch['last_active'][s]) + 1  # keys beyond the segment's last depth-2 position are never seen
            masks.append(((torch.arange(span, device=ids.device)[None, :] <= p2[:, None]),
                          (p2[None, :] <= p2[:, None]), span))
    with torch.set_grad_enabled(grad):
        cos, sin = model.model.rotary_emb(x2, pos2)
        for layer, (k1, v1) in zip(layers, histories):
            attn = layer.self_attn
            q, k, v = attn.project(layer.input_layernorm(x2), cos, sin, True)
            outs = []
            for s, (m1, m2, span) in zip(live, masks):
                a, b, start = abounds[s], abounds[s + 1], bounds[s]
                outs.append(second_pass_attention(q[:, :, a:b], k1[:, :, start:start + span], v1[:, :, start:start + span],
                                                  k[:, :, a:b], v[:, :, a:b], m1, m2, attn.head_dim ** -0.5))
            out = torch.cat(outs, dim=2)
            x2 = x2 + attn.o_proj(out.transpose(1, 2).reshape(1, x2.shape[1], -1), True)
            x2 = x2 + layer.mlp(layer.post_attention_layernorm(x2), True)
        final = first + model.lm_head(model.model.norm(x2), True)[0]
    return first, final


def second_pass_attention(q, k1, v1, k2, v2, mask1, mask2, scale):
    """Attention of one problem's pass-2 queries over its pass-1 K/V (positions <= its last depth-2 position) and its
    pass-2 K/V: the engine's masked kernel on equal head counts, on that problem's keys only."""
    groups = q.shape[1] // k1.shape[1]
    allowed = torch.cat((mask1, mask2), dim=1)
    mask = torch.zeros(allowed.shape, dtype=q.dtype, device=q.device).masked_fill_(~allowed, torch.finfo(q.dtype).min)
    return F.scaled_dot_product_attention(q, torch.cat((k1, k2), 2).repeat_interleave(groups, 1),
                                          torch.cat((v1, v2), 2).repeat_interleave(groups, 1),
                                          attn_mask=mask[None, None], scale=scale)


def pack_losses(first, final, batch, loss):
    keep, t_ids, t_probs = batch['keep'], batch['t_ids'], batch['t_probs']
    logits = final[keep]
    if loss == 'top1':
        return F.cross_entropy(logits.float(), t_ids[:, 0], reduction='none')
    return cross_entropy(logits, t_ids, t_probs)


def evaluate(model, items, pack_tokens):
    """Same metrics as lora_second_pass.evaluate; sums stay on the GPU until the end."""
    device = model.device
    sums = torch.zeros(6, dtype=torch.float64, device=device)
    with torch.no_grad():
        for batch in prefetch(make_packs(items, pack_tokens)):
            if not batch['scored']:
                continue
            batch = to_device(batch, device)
            first, final = packed_two_pass(model, batch, grad=False)
            keep, t_ids, t_probs = batch['keep'], batch['t_ids'], batch['t_probs']
            one, two = cross_entropy(first[keep], t_ids, t_probs), cross_entropy(final[keep], t_ids, t_probs)
            sums += torch.stack((torch.tensor(float(len(one)), device=device, dtype=torch.float64),
                                 one.sum().double(), two.sum().double(), (two < one).sum().double(),
                                 (first[keep].argmax(-1) == t_ids[:, 0]).sum().double(),
                                 (final[keep].argmax(-1) == t_ids[:, 0]).sum().double()))
    s = sums.tolist()
    n = max(1., s[0])
    return dict(positions=int(s[0]), teacher_ce_one_pass=s[1] / n, teacher_ce_two_passes=s[2] / n,
                second_pass_helps=s[3] / n, top1_one_pass=s[4] / n, top1_two_passes=s[5] / n)


# --------------------------------------------------------------------------------------------------- commands

def load_model(path):
    from tah.engine.model import EagerTaHModel
    model = EagerTaHModel.from_pretrained(str(path), device='cuda').eval()
    model.requires_grad_(False)
    return model


def parity_command(args):
    """Old two_pass per problem vs packed_two_pass on the same problems: logits and adapter gradients."""
    from research.bandit_router.lora_second_pass import problem_tensors, teacher_targets, two_pass
    model = load_model(args.model)
    modules = adapter_modules(model)
    params = [p for m in modules.values() for p in (m.lora_A, m.lora_B)]
    for p in params:
        p.requires_grad_(True)
    data = torch.load(args.data, weights_only=False)
    problems = [p for p in data['problems'] if not p['validation']][:args.problems]
    # reference: one problem at a time, gradients summed
    start = time.time()
    old_final, old_first = [], []
    for problem in problems:
        ids, depths = problem_tensors(problem, model.device)
        first, final, active = two_pass(model, ids, depths, grad=True)
        t_ids, t_probs, keep = teacher_targets(args.teacher_dir, problem, active, model.device)
        cross_entropy(final[keep], t_ids, t_probs).sum().backward()
        old_first.append(first.detach())
        old_final.append(final.detach())
    torch.cuda.synchronize()
    old_seconds = time.time() - start
    old_grads = [p.grad.float().clone() for p in params]
    for p in params:
        p.grad = None
    items = load_items(problems, args.teacher_dir)
    start = time.time()
    new_first, new_final = [], []
    for batch in prefetch(make_packs(items, args.pack_tokens)):
        batch = to_device(batch, model.device)
        first, final = packed_two_pass(model, batch, grad=True)
        pack_losses(first, final, batch, 'topk').sum().backward()
        new_first.append(first.detach())
        new_final.append(final.detach())
    torch.cuda.synchronize()
    new_seconds = time.time() - start
    new_grads = [p.grad.float() for p in params]
    of, nf = torch.cat(old_final).float(), torch.cat(new_final).float()
    o1, n1 = torch.cat(old_first).float(), torch.cat(new_first).float()
    g_old, g_new = torch.cat([g.flatten() for g in old_grads]), torch.cat([g.flatten() for g in new_grads])
    report = dict(problems=len(problems), rows=len(of),
                  first_max_abs_diff=float((o1 - n1).abs().max()), first_argmax_agree=float((o1.argmax(-1) == n1.argmax(-1)).float().mean()),
                  final_max_abs_diff=float((of - nf).abs().max()), final_argmax_agree=float((of.argmax(-1) == nf.argmax(-1)).float().mean()),
                  final_logit_scale=float(of.abs().max()),
                  grad_cosine=float(F.cosine_similarity(g_old, g_new, dim=0)),
                  grad_norm_ratio=float(g_new.norm() / g_old.norm()),
                  seconds_old=round(old_seconds, 2), seconds_new=round(new_seconds, 2))
    print(json.dumps(report, indent=2))


def train_command(args):
    torch.manual_seed(args.seed)
    model = load_model(args.model)
    modules = adapter_modules(model)
    params = [p for m in modules.values() for p in (m.lora_A, m.lora_B)]
    for p in params:
        p.requires_grad_(True)
    masters = [p.detach().float().clone().requires_grad_(True) for p in params]
    optimizer = torch.optim.Adam(masters, lr=args.lr, fused=True)
    data = torch.load(args.data, weights_only=False)
    train = [p for p in data['problems'] if not p['validation']]
    validation = [p for p in data['problems'] if p['validation']]
    random.Random(args.seed).shuffle(train)
    if args.train_problems:
        train = train[:args.train_problems]
    t0 = time.time()
    train_items = load_items(train, args.teacher_dir)
    validation_items = load_items(validation[:args.validation_limit], args.teacher_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = (args.output_dir / 'log.jsonl').open('a')

    def record(entry):
        log.write(json.dumps(entry) + '\n')
        log.flush()
        print(json.dumps(entry), flush=True)

    def save(name):
        torch.save({n: (m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone()) for n, m in modules.items()},
                   args.output_dir / name)

    def measure():
        out = dict(validation=evaluate(model, validation_items, args.pack_tokens))
        if args.eval_train:
            out['train_set'] = evaluate(model, train_items, args.pack_tokens)
        return out

    (args.output_dir / 'settings.json').write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'func'}
        | dict(train_problems=len(train), validation_problems=len(validation_items), adapter_tensors=len(params),
               loading_seconds=round(time.time() - t0)), indent=2))
    start = time.time()
    current = measure()
    best = current['validation']
    record(dict(epoch=0, step=0, **current, seconds=round(time.time() - start)))
    save('adapter_best.pt')
    step = 0
    rng = random.Random(args.seed + 1)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_items)
        packs = make_packs(train_items, args.pack_tokens)
        running = torch.zeros((), dtype=torch.float64, device=model.device)
        count = logged = 0
        for i, batch in enumerate(prefetch(packs)):
            if batch['scored']:
                batch = to_device(batch, model.device)
                first, final = packed_two_pass(model, batch, grad=True)
                losses = pack_losses(first, final, batch, args.loss)
                (losses.sum() / args.positions_per_step).backward()
                running += losses.detach().sum().double()
                count += batch['scored']
                logged += batch['scored']
            if count >= args.positions_per_step or i == len(packs) - 1:
                grads = [p.grad for p in params]
                for p, m, g in zip(params, masters, grads):
                    m.grad = None if g is None else g.float()
                    p.grad = None
                torch.nn.utils.clip_grad_norm_(masters, args.max_grad_norm, foreach=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    torch._foreach_copy_(params, masters)
                step += 1
                count = 0
                if step % args.log_every == 0:
                    record(dict(epoch=epoch, step=step, packs=i + 1, train_loss=float(running) / max(1, logged),
                                seconds=round(time.time() - start)))
                    running.zero_()
                    logged = 0
        if not (epoch <= 2 or epoch % args.eval_every == 0 or epoch == args.epochs):
            continue
        current = measure()
        improved = current['validation']['teacher_ce_two_passes'] < best['teacher_ce_two_passes']
        record(dict(epoch=epoch, step=step, **current, best=improved, seconds=round(time.time() - start)))
        save(f'adapter_epoch{epoch}.pt')
        if improved:
            best = current['validation']
            save('adapter_best.pt')
    (args.output_dir / 'summary.json').write_text(json.dumps(dict(best_validation=best, seconds=time.time() - start), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for name, func in (('parity', parity_command), ('train', train_command)):
        s = sub.add_parser(name)
        s.set_defaults(func=func)
        s.add_argument('--data', type=Path, required=True)
        s.add_argument('--teacher-dir', type=Path, required=True)
        s.add_argument('--model', type=Path, default=Path('models/TaH-plus-0.6B-bandit-v2'))
        s.add_argument('--pack-tokens', type=int, default=16384, help='tokens per packed sequence')
    par = sub.choices['parity']
    par.add_argument('--problems', type=int, default=20)
    t = sub.choices['train']
    t.add_argument('--output-dir', type=Path, required=True)
    t.add_argument('--loss', choices=('topk', 'top1'), default='topk',
                   help='topk: cross-entropy to the teacher top-20 (lora_second_pass); top1: to its top token only')
    t.add_argument('--train-problems', type=int, help='first N shuffled training problems only (capacity test)')
    t.add_argument('--eval-train', action='store_true', help='also report the metrics on the training problems')
    t.add_argument('--epochs', type=int, default=2)
    t.add_argument('--eval-every', type=int, default=5,
                   help='measure and save after epochs 1, 2, every N-th and the last (default 5)')
    t.add_argument('--lr', type=float, default=5e-5)
    t.add_argument('--positions-per-step', type=int, default=2048, help='second-pass positions per optimizer step')
    t.add_argument('--max-grad-norm', type=float, default=1.0)
    t.add_argument('--validation-limit', type=int, default=None, help='first N validation problems only')
    t.add_argument('--log-every', type=int, default=20)
    t.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
