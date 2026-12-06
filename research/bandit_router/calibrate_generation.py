"""Match a router checkpoint's second-pass rate to the checkpoint decider's in free generation.

Thresholds fitted on teacher-forced reference solutions do not keep the two deciders' rates
equal when the model writes its own text (8 GSM8K problems: decider 1.09% of generated tokens,
v2 router 3.04%). For a comparison at equal compute this generates answers to the same
held-out MoT questions (no benchmark data) with both checkpoints, as the evaluation harness
prompts them (chat template, sampling of the eval recipe), and bisects the router's bfloat16
threshold until its share of generated tokens with two passes matches the decider's.

Writes `--output` (JSON): the questions used, the decider's rate, every router threshold tried
and its rate, and the chosen threshold (the tried value with the closest rate).
"""
import argparse
import json
from pathlib import Path

import torch
import yaml

from .core import problem_split
from .run import load_references


def rate(model, config, prompts, args):
    from tah.engine import Request, SamplingParams, TaHEngine
    engine = TaHEngine(str(model), config_override=config, max_batch_size=args.batch_size)
    requests = [Request(p, max_new_tokens=args.max_new_tokens, seed=args.seed + i) for i, p in enumerate(prompts)]
    results = engine.generate(requests, SamplingParams(temperature=config['temperature'], top_k=config['top_k'],
                                                       top_p=config['top_p'], min_p=config.get('min_p', 0.0)))
    passes = [c for r in results for c in r.generated_pass_counts]
    out = dict(tokens=len(passes), two_pass_fraction=sum(c >= 2 for c in passes) / len(passes),
               truncated=sum(r.finish_reason == 'length' for r in results))
    del engine
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--references', type=Path, required=True, help='MoT references; the validation split is used')
    p.add_argument('--base-model', type=Path, default=Path('models/TaH-plus-0.6B'))
    p.add_argument('--base-config', type=Path, default=Path('script/tah/recipes/qwen3_0.6/eval_tah.yaml'))
    p.add_argument('--router-model', type=Path, required=True)
    p.add_argument('--router-config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--problems', type=int, default=256)
    p.add_argument('--max-new-tokens', type=int, default=4096)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--steps', type=int, default=6, help='bisection steps')
    p.add_argument('--low', type=float, default=0.484375, help='threshold with a rate above the target')
    p.add_argument('--high', type=float, default=0.99)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    from transformers import AutoTokenizer
    records = load_references(args.references)
    _, validation = problem_split(records, 42, 0.1)
    chosen = [r for r, v in zip(records, validation) if v][:args.problems]
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model))
    prompts = [tokenizer.apply_chat_template([dict(role='user', content=r['question'])], tokenize=False,
                                             add_generation_prompt=True) for r in chosen]
    base_config = yaml.safe_load(args.base_config.read_text())
    router_config = yaml.safe_load(args.router_config.read_text())
    report = dict(problem_ids=[r['id'] for r in chosen], settings=vars(args) | dict(
        references=str(args.references), base_model=str(args.base_model), base_config=str(args.base_config),
        router_model=str(args.router_model), router_config=str(args.router_config), output=str(args.output)))
    report['decider'] = rate(args.base_model, base_config, prompts, args)
    target = report['decider']['two_pass_fraction']
    print(json.dumps(dict(decider=report['decider'])), flush=True)
    low, high, tried = args.low, args.high, []
    for _ in range(args.steps):
        middle = float(torch.tensor((low + high) / 2).to(torch.bfloat16))
        config = dict(router_config, iter_decider_kwargs=dict(router_config['iter_decider_kwargs'], threshold=middle))
        result = dict(threshold=middle, **rate(args.router_model, config, prompts, args))
        tried.append(result)
        print(json.dumps(result), flush=True)
        if result['two_pass_fraction'] > target:
            low = middle
        else:
            high = middle
        if middle in (low, high) and abs(high - low) < 1e-3:
            break
    report['router_tried'] = tried
    best = min(tried, key=lambda r: abs(r['two_pass_fraction'] - target))
    report['chosen_threshold'] = best['threshold']
    report['chosen'] = best
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(target=target, chosen=best)), flush=True)


if __name__ == '__main__':
    main()
