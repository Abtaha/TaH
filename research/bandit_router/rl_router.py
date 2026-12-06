"""Sequence-level RL of the router: REINFORCE with group baselines on answer correctness.

The v2 router learned a local, teacher-forced signal (one-step token loss on reference text). This
trains the exported decider-shaped router on what the benchmarks measure: whether the model's own
answer is right. No engine code changes; everything goes through `TaHEngine(decider_factory=...)`
and the reference teacher-forcing forward `EagerTaHModel.forward(iter_count_labels=...)`.

Policy. At every token the router's raw output s gives a stochastic decision
`continue ~ Bernoulli(sigmoid((s - c) / tau))`, c = logit(deployment threshold). In generation it is
sampled as `(s - c) / tau + g > 0` with logistic noise g = logit(u), where u is a hash of the token's
final hidden state and a per-call salt: deterministic, graph-safe, no engine RNG. With noise off it is
the deterministic deployment rule (`s > c`).

One step. P problems; for each, K rollouts that share the token-sampling seed (`Request.seed`) and
differ only in the routing noise (K engine calls, salt k), so reward differences within a group come
from routing. Reward = correct (the benchmarks' MATH500 grader against the reference's final boxed
answer) - lambda * share of tokens with a second pass. Advantage = reward minus the group mean,
divided by the group standard deviation; only groups with both right and wrong answers are used
(elsewhere the rewards differ by the small penalty alone, which normalisation would inflate). For every kept
rollout the realised decisions are replayed with `EagerTaHModel.forward(iter_count_labels=...)`,
which gives the router's inputs on the exact history; then
  loss = -sum_i A_i sum_t log pi(a_it | x_it) / T + beta * sum_it KL(pi(x_it) || pi_0(x_it)) / T,
T the number of decisions in the step, pi_0 the starting router. Adam on a float32 copy of the router;
its weights are copied in place into the engine's bfloat16 decider after each step (the captured CUDA
graphs read them).

Decisions recorded by the engine: `prompt_pass_counts[i]` is the depth of prompt position i;
`generated_pass_counts[j]` is the depth of the input position that produced generated token j (so
entry 0 repeats the last prompt position). The replayed sequence is prompt + generated[:-1] with
labels prompt_pass_counts + generated_pass_counts[1:].

Subcommands:
  pool   problems with a gold answer, from on-policy answers (generate_onpolicy.py output): those that
         finished within the token cap, graded; writes POOL (jsonl).
  train  the RL loop; OUT/log.jsonl (one line per step), OUT/state.pt (resumable), OUT/router_stepN.pt.
  export a TaH checkpoint directory from OUT/state.pt (links to the base checkpoint, as export_decider).
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
import yaml

from .run import load_references


def gold_answer(reference):
    """Content of the last \\boxed{...} after the reasoning, or None."""
    text = reference.split('</think>')[-1]
    start = text.rfind('\\boxed{')
    if start < 0:
        return None
    i, depth = start + len('\\boxed{'), 1
    for j in range(i, len(text)):
        depth += {'{': 1, '}': -1}.get(text[j], 0)
        if depth == 0:
            answer = text[i:j].strip()
            return answer or None
    return None


def grade(output, gold):
    from tah.evaluate.matheval import MathEvaluator
    try:
        return bool(MathEvaluator('latex').rule_judge(output, gold)[0])
    except Exception:
        return False


class StochasticDecider(nn.Module):
    """Engine decider: the native router plus hashed logistic noise (see the module docstring)."""

    def __init__(self, native, threshold, tau, hidden_size):
        super().__init__()
        self.native, self.max_iter, self.topk = native, native.max_iter, native.topk
        device = native.threshold.device
        self.register_buffer('center', torch.tensor(math.log(threshold / (1 - threshold)), device=device))
        self.register_buffer('inv_tau', torch.tensor(1 / tau, device=device))
        self.register_buffer('salt', torch.tensor(0., device=device))
        self.register_buffer('noise_on', torch.tensor(1., device=device))
        g = torch.Generator().manual_seed(20261206)
        self.register_buffer('projection', torch.randn(hidden_size, generator=g).to(device))

    def selected_layers(self, layer_count):
        return self.native.selected_layers(layer_count)

    def forward(self, logits, depth, hidden=None, labels=None, *, hidden_indices=None):
        keep, raw, probability = self.native(logits, depth, hidden, labels, hidden_indices=hidden_indices)
        if isinstance(depth, int) and depth >= self.max_iter:
            return keep, raw, probability
        x = torch.sin(hidden[..., -1, :].float() @ self.projection + self.salt) * 43758.5453
        u = (x - torch.floor(x)).clamp(1e-6, 1 - 1e-6)
        z = (raw.float() - self.center) * self.inv_tau + self.noise_on * (torch.log(u) - torch.log1p(-u))
        keep = z > 0
        if not isinstance(depth, int):
            keep = keep & (depth < self.max_iter)
        return keep, raw, probability


class ForcedCapture(nn.Module):
    """Teacher-forcing decider: takes the recorded depths, keeps the router's depth-1 inputs."""

    def __init__(self, native):
        super().__init__()
        self.native, self.max_iter, self.records = native, native.max_iter, []

    def selected_layers(self, layer_count):
        return self.native.selected_layers(layer_count)

    def forward(self, logits, depth, hidden=None, labels=None, *, hidden_indices=None):
        keep = (labels > depth) & (depth < self.max_iter)
        if depth == 1:
            index = torch.tensor(self.native.selected_layers(hidden.shape[-2] - 1), device=hidden.device)
            self.records.append((hidden.index_select(-2, index).flatten(-2).clone(),
                                 logits.topk(self.native.topk, dim=-1).values.clone()))
        zero = torch.zeros(logits.shape[:-1], dtype=logits.dtype, device=logits.device)
        return keep, zero, zero


def router_raw(router, features, top):
    x = router.combined_projection(torch.cat((features, router.logits_projection(top)), dim=-1))
    return router.backbone(x).squeeze(-1)


def float_router(model_path, device):
    from tah.engine.decider import MLPIterDecider
    payload = torch.load(Path(model_path) / 'iter_decider.bin', map_location='cpu', weights_only=True)
    router = MLPIterDecider(**payload['init_args'], dtype=torch.float32)
    router.load_state_dict({k: v.float() for k, v in payload['state_dict'].items()})
    if router.normalize_input:
        raise ValueError('normalize_input routers are not supported')
    return router.to(device).eval(), payload


def replay(model, capture, prompt_ids, result):
    """Router inputs at every recorded depth-1 decision, and the decisions (1 = continue)."""
    ids = list(prompt_ids) + list(result.token_ids[:-1])
    labels = list(result.prompt_pass_counts) + list(result.generated_pass_counts[1:])
    if len(labels) != len(ids):
        raise ValueError(f'pass counts do not align: {len(labels)} labels for {len(ids)} tokens')
    native = model.eval_iter_decider
    capture.records = []
    model.eval_iter_decider = capture
    try:
        model.forward(torch.tensor(ids, dtype=torch.long), iter_count_labels=torch.tensor(labels, dtype=torch.long))
    finally:
        model.eval_iter_decider = native
    (features, top), = capture.records
    with torch.inference_mode(False):
        return features.clone(), top.clone(), torch.tensor(labels, device=features.device) >= 2


def pool_command(args):
    originals = {r['id']: r for r in load_references(args.references)}
    rows, missing = [], 0
    for line in args.onpolicy.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        gold = gold_answer(originals[r['id']]['reference'])
        if gold is None:
            missing += 1
            continue
        if r['finish_reason'] != 'eos' and not args.keep_truncated:
            continue
        rows.append(dict(id=r['id'], question=r['question'], gold=gold, onpolicy_tokens=r['reference_tokens'],
                         onpolicy_correct=grade(r['reference'], gold)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    summary = dict(problems=len(rows), no_gold=missing, onpolicy_correct=sum(r['onpolicy_correct'] for r in rows),
                   mean_tokens=sum(r['onpolicy_tokens'] for r in rows) / max(1, len(rows)))
    args.output.with_suffix('.json').write_text(json.dumps(dict(settings={k: str(v) for k, v in vars(args).items()
                                                                          if k != 'func'}, summary=summary), indent=2))
    print(json.dumps(summary))


def bernoulli_kl(logit_p, logit_q):
    p = logit_p.sigmoid()
    return p * (F.logsigmoid(logit_p) - F.logsigmoid(logit_q)) + (1 - p) * (F.logsigmoid(-logit_p) - F.logsigmoid(-logit_q))


def train_command(args):
    from tah.engine import Request, SamplingParams, TaHEngine
    from transformers import AutoTokenizer
    torch.manual_seed(args.seed)
    config = yaml.safe_load(args.config.read_text())
    threshold = float(config['iter_decider_kwargs']['threshold'])
    pool = [json.loads(line) for line in args.pool.read_text().splitlines() if line.strip()]
    random.Random(args.seed).shuffle(pool)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    holder = {}

    def factory(model):
        native = model.eval_iter_decider or model.iter_decider
        holder['native'] = native
        holder['decider'] = StochasticDecider(native, threshold, args.tau, model.config['hidden_size'])
        return holder['decider']

    engine = TaHEngine(str(args.model), config_override=config, max_batch_size=args.batch_size,
                       memory_fraction=args.memory_fraction, decider_factory=factory)
    decider, native, model = holder['decider'], holder['native'], engine.model
    capture = ForcedCapture(native)
    device = native.threshold.device
    router, _ = float_router(args.model, device)
    reference, _ = float_router(args.model, device)
    reference.requires_grad_(False)
    params = [p for n, p in router.named_parameters() if n != 'threshold']
    optimizer = torch.optim.Adam(params, lr=args.lr)
    center = decider.center.item()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path, log_path = args.output_dir / 'state.pt', args.output_dir / 'log.jsonl'
    start_step = 0
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        router.load_state_dict(state['router'])
        optimizer.load_state_dict(state['optimizer'])
        start_step = state['step']
    (args.output_dir / 'settings.json').write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'func'}
        | dict(threshold=threshold, center=center, pool_size=len(pool)), indent=2))

    def sync():
        with torch.no_grad():
            source = dict(router.named_parameters())
            for name, p in native.named_parameters():
                if name != 'threshold':
                    p.copy_(source[name].to(p.dtype))

    sync()
    sampling = SamplingParams(temperature=config['temperature'], top_k=config['top_k'], top_p=config['top_p'],
                              min_p=config.get('min_p', 0.0))
    for step in range(start_step, args.steps):
        t0 = time.time()
        first = step * args.problems
        problems = [pool[(first + i) % len(pool)] for i in range(args.problems)]
        prompt_ids = [tokenizer.apply_chat_template([dict(role='user', content=p['question'])], tokenize=True,
                                                    add_generation_prompt=True) for p in problems]
        rollouts = []  # [problem][k] = (result, correct, reward)
        decider.noise_on.fill_(1.)
        for k in range(args.group):
            decider.salt.fill_(1.6180339 * (step * args.group + k) + 0.5)
            requests = [Request(ids, max_new_tokens=args.max_new_tokens, seed=args.seed + first + i)
                        for i, ids in enumerate(prompt_ids)]
            results = engine.generate(requests, sampling)
            for i, (p, r) in enumerate(zip(problems, results)):
                correct = grade(r.text, p['gold'])
                passes = r.generated_pass_counts
                share = sum(c >= 2 for c in passes) / max(1, len(passes))
                if k == 0:
                    rollouts.append([])
                rollouts[i].append((r, correct, float(correct) - args.length_lambda * share, share))
        t_generate = time.time() - t0
        kept, decisions = [], 0
        for i, group in enumerate(rollouts):
            # Only groups with both right and wrong answers: otherwise the rewards differ by the small
            # second-pass penalty alone, which normalisation would blow up to full-size advantages.
            if len({g[1] for g in group}) < 2:
                continue
            rewards = torch.tensor([g[2] for g in group])
            advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
            for (r, _, _, _), a in zip(group, advantages.tolist()):
                kept.append((i, r, a))
                decisions += len(r.prompt_pass_counts) + max(0, len(r.token_ids) - 1)
        optimizer.zero_grad(set_to_none=True)
        stats = dict(pg=0., kl=0., chosen=0., expected=0.)
        for i, r, a in kept:
            features, top, chosen = replay(model, capture, prompt_ids[i], r)
            with torch.no_grad():
                raw0 = router_raw(reference, features.float(), top.float())
            raw = router_raw(router, features.float(), top.float())
            logit = (raw - center) / args.tau
            logp = torch.where(chosen, F.logsigmoid(logit), F.logsigmoid(-logit))
            kl = bernoulli_kl(logit, (raw0 - center) / args.tau)
            loss = (-a * logp.sum() + args.beta * kl.sum()) / decisions
            loss.backward()
            stats['pg'] += float(-a * logp.sum()) / decisions
            stats['kl'] += float(kl.sum()) / decisions
            stats['chosen'] += float(chosen.sum()) / decisions
            stats['expected'] += float(logit.sigmoid().sum()) / decisions
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)) if kept else 0.
        if kept:
            optimizer.step()
            sync()
        flat = [g for group in rollouts for g in group]
        entry = dict(step=step + 1, accuracy=sum(g[1] for g in flat) / len(flat),
                     reward=sum(g[2] for g in flat) / len(flat), two_pass_share=sum(g[3] for g in flat) / len(flat),
                     truncated=sum(g[0].finish_reason == 'length' for g in flat) / len(flat),
                     mean_tokens=sum(len(g[0].token_ids) for g in flat) / len(flat),
                     groups_used=len({i for i, _, _ in kept}), rollouts_used=len(kept), decisions=decisions,
                     grad_norm=grad_norm, generate_seconds=round(t_generate), seconds=round(time.time() - t0), **stats)
        with log_path.open('a') as stream:
            stream.write(json.dumps(entry) + '\n')
        print(json.dumps(entry), flush=True)
        torch.save(dict(router=router.state_dict(), optimizer=optimizer.state_dict(), step=step + 1), state_path)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            torch.save(router.state_dict(), args.output_dir / f'router_step{step + 1}.pt')


def export_command(args):
    state = torch.load(args.state, map_location='cpu', weights_only=False)
    state = state.get('router', state)
    payload = torch.load(args.base_model / 'iter_decider.bin', map_location='cpu', weights_only=True)
    config = json.loads((args.base_model / 'tah_config.json').read_text())
    threshold = torch.tensor(args.threshold).to(torch.bfloat16)
    work = args.output_dir.with_name(args.output_dir.name + '.tmp')
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for item in args.base_model.iterdir():
        if item.name not in ('iter_decider.bin', 'tah_config.json', 'export.json'):
            os.symlink(item.resolve(), work / item.name)
    bf16 = {k: v.to(torch.bfloat16) for k, v in state.items()}
    bf16['threshold'] = threshold
    torch.save(dict(payload, state_dict=bf16), work / 'iter_decider.bin')
    config['iter_decider_kwargs']['threshold'] = float(threshold)
    (work / 'tah_config.json').write_text(json.dumps(config, indent=2))
    (work / 'export.json').write_text(json.dumps(dict(source=str(args.state), base_model=str(args.base_model),
                                                      threshold=float(threshold), threshold_dtype='bfloat16'), indent=2))
    work.rename(args.output_dir)
    print(f'exported {args.output_dir}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser('pool')
    c.add_argument('--onpolicy', type=Path, required=True, help='generate_onpolicy.py output')
    c.add_argument('--references', type=Path, required=True, help='original MoT references (gold answers)')
    c.add_argument('--output', type=Path, required=True)
    c.add_argument('--keep-truncated', action='store_true')
    c.set_defaults(func=pool_command)
    t = sub.add_parser('train')
    t.add_argument('--pool', type=Path, required=True)
    t.add_argument('--model', type=Path, default=Path('models/TaH-plus-0.6B-bandit-v2'))
    t.add_argument('--config', type=Path, default=Path('research/bandit_router/eval/paper085/eval_tah_bandit_v2_085.yaml'))
    t.add_argument('--output-dir', type=Path, required=True)
    t.add_argument('--steps', type=int, default=24)
    t.add_argument('--problems', type=int, default=64, help='problems per step (one engine call per rollout)')
    t.add_argument('--group', type=int, default=8, help='rollouts per problem (K)')
    t.add_argument('--max-new-tokens', type=int, default=4096)
    t.add_argument('--tau', type=float, default=0.2,
                   help='policy temperature on the router logit (0.2: stochastic two-pass share 6.0%% vs 5.2%% deterministic)')
    t.add_argument('--length-lambda', type=float, default=1.0, help='reward penalty per unit share of second passes')
    t.add_argument('--beta', type=float, default=0.05, help='KL to the starting router, per decision')
    t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--max-grad-norm', type=float, default=1.0)
    t.add_argument('--batch-size', type=int, default=64)
    t.add_argument('--memory-fraction', type=float, default=0.6)
    t.add_argument('--save-every', type=int, default=4)
    t.add_argument('--seed', type=int, default=42)
    t.set_defaults(func=train_command)
    e = sub.add_parser('export')
    e.add_argument('--state', type=Path, required=True, help='OUT/state.pt or OUT/router_stepN.pt')
    e.add_argument('--base-model', type=Path, default=Path('models/TaH-plus-0.6B-bandit-v2'))
    e.add_argument('--threshold', type=float, default=0.38671875)
    e.add_argument('--output-dir', type=Path, required=True)
    e.set_defaults(func=export_command)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
