"""Correctness check of `ceiling.py`: greedy generation, then teacher forcing of the generated text.

With greedy decoding every generated token must be the most likely token of the distribution it was sampled
from: at answer positions the engine ran with two passes (depth 2), the strong model's first-pass argmax; at
the others, the 0.6B's argmax. Both are recomputed by teacher forcing prompt + answer one request at a time
(`forward_chunk`: 0.6B with its decider, strong model first pass only) and compared with the engine's tokens
and depths. Batched decode and chunked teacher forcing differ only in BF16 rounding, so agreement should be
~99-100% (a near-tie can flip an argmax or a decider decision; positions after a flip still compare the same
text). Also runs a sampled pass (temperature 0.6, top-k 20) and reports how many tokens were drawn from the
strong model and their top-1 agreement with the 0.6B.

  python -m research.bandit_router.ceiling_check --model models/TaH-plus-0.6B --strong models/TaH-plus-1.7B \
      [--config research/bandit_router/eval/paper085/eval_tah_085.yaml] [--overlap 0|1]
"""
import argparse
import json

import torch
import yaml

QUESTIONS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "Find the remainder when $2^{100}$ is divided by 7.",
    "A rectangle has perimeter 30 and its length is twice its width. What is its area?",
    "How many positive divisors does 360 have?",
    "Solve for x: 3x + 7 = 2x - 5.",
    "What is the sum of the interior angles of a hexagon, in degrees?",
    "If $f(x) = x^2 - 3x + 2$, find all real x with f(x) = 0.",
    "A train travels 180 km in 2.5 hours. What is its average speed in km/h?",
]


def teacher_forced(model, tokens, chunk=512):
    """Cumulative logits argmax and pass count at every input position (one request, own pool)."""
    from tah.engine.kv_cache import SlotPool
    cfg = model.config
    pool = SlotPool(len(tokens) * model.max_iter, cfg['num_hidden_layers'], cfg['num_key_value_heads'],
                    cfg['head_dim'], model.max_iter, device=model.device, dtype=model.dtype)
    request = pool.create_request('check', context_limit=len(tokens))
    top, depth = [], []
    for start in range(0, len(tokens), chunk):
        out = model.forward_chunk(tokens[start:start + chunk], pool, request, start_position=start)
        top.append(out.logits.argmax(-1))
        depth.append(out.iter_count)
    return torch.cat(top).tolist(), torch.cat(depth).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--strong', required=True)
    p.add_argument('--config', help='eval recipe YAML (decider threshold etc.), as the harness passes it')
    p.add_argument('--max-new-tokens', type=int, default=768)
    p.add_argument('--overlap', type=int, choices=(0, 1), default=1)
    p.add_argument('--device', default='cuda', help='cpu runs the engine development path (needs --kv-capacity)')
    p.add_argument('--kv-capacity', type=int, help='total KV entries (split between the two models)')
    p.add_argument('--questions', type=int, default=len(QUESTIONS))
    args = p.parse_args()
    from transformers import AutoTokenizer
    from tah.engine import Request, SamplingParams
    from .ceiling import CeilingEngine
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [tokenizer.apply_chat_template([dict(role='user', content=q)], add_generation_prompt=True, tokenize=True)
               for q in QUESTIONS[:args.questions]]
    config = yaml.safe_load(open(args.config)) if args.config else None
    engine = CeilingEngine(args.model, config, strong_path=args.strong, max_batch_size=len(prompts),
                           max_new_tokens=args.max_new_tokens, memory_fraction=.6, overlap=bool(args.overlap),
                           device=args.device, kv_capacity=args.kv_capacity)
    greedy = engine.generate([Request(x, args.max_new_tokens, i) for i, x in enumerate(prompts)],
                             SamplingParams(temperature=0., do_sample=False))
    report = dict(greedy_run=engine.last_run['ceiling'], restarts=engine.last_run['restarts'])
    counts = dict(depth_agree=0, positions=0, strong_rows=0, strong_match=0, own_rows=0, own_match=0)
    with torch.inference_mode():
        for prompt, result in zip(prompts, greedy):
            tokens = prompt + result.token_ids
            own_top, own_depth = teacher_forced(engine.model, tokens)
            strong_top, _ = teacher_forced(engine.strong, tokens)
            for i in range(1, len(result.token_ids)):  # token 0 is sampled at prefill, always from the 0.6B
                position = len(prompt) + i - 1  # input position that predicts answer token i
                depth = result.generated_pass_counts[i]
                counts['positions'] += 1
                counts['depth_agree'] += depth == own_depth[position]
                if depth == 2:
                    counts['strong_rows'] += 1
                    counts['strong_match'] += result.token_ids[i] == strong_top[position]
                else:
                    counts['own_rows'] += 1
                    counts['own_match'] += result.token_ids[i] == own_top[position]
    report.update(counts, depth_agreement=counts['depth_agree'] / max(counts['positions'], 1),
                  strong_token_is_strong_argmax=counts['strong_match'] / max(counts['strong_rows'], 1),
                  own_token_is_own_argmax=counts['own_match'] / max(counts['own_rows'], 1))
    engine.generate([Request(x, args.max_new_tokens, i) for i, x in enumerate(prompts)],
                    SamplingParams(temperature=.6, top_p=.95, top_k=20))
    report.update(sampled_run=engine.last_run['ceiling'], sampled_restarts=engine.last_run['restarts'],
                  sampled_tokens_per_second=round(engine.last_run['tokens_per_second'], 1),
                  memory=engine.memory_budget['ceiling'], overlap=engine.overlap, device=args.device)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
