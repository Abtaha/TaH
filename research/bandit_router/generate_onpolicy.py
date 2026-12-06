"""On-policy references: a checkpoint's own answers to MoT training questions.

On-policy distillation (DAgger-style) of the router: collection v2 normally teacher-forces the
MoT reference solutions, text the 0.6B model never writes itself. This script lets a checkpoint
(the exported router, at its evaluation threshold) answer training questions in free generation,
prompted as the evaluation harness and `calibrate_generation.py` prompt it (chat template,
sampling of the eval recipe), and writes the answers in the `references.jsonl` format, so
teacher.py, `engine_run collect` (with `--model` = the same checkpoint and
`--imitation-threshold` = its threshold, so the decision history follows the router), pack_v2
and train_v2 run on them unchanged.

Questions: `--problems` taken in a fixed random order (`--seed`) from the train side of
`problem_split(records, 42, 0.1)` of `--references`, so validation questions of the original
collection are never used. Answers longer than `--max-new-tokens` are cut there (finish
reason `length`, kept: they are states the router visits). The answer is the generated token
ids decoded with special tokens and without the final end-of-turn token; an answer that does not
re-tokenize to at most `--max-new-tokens` tokens is dropped (counted in the summary).

Output: OUTPUT (jsonl, one record per problem: id, question, reference, reference_tokens,
source, finish_reason, two_pass_fraction) and OUTPUT.json (settings and a summary). Problems
are generated in blocks of `--block` and appended, so an interrupted run resumes with the same
command (finished ids are skipped).
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import yaml

from .core import problem_split
from .run import load_references


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--references', type=Path, required=True, help='MoT references; the train split is used')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True, help='eval recipe (sampling and decider threshold)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--problems', type=int, default=4000)
    p.add_argument('--max-new-tokens', type=int, default=4096)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--block', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    from tah.engine import Request, SamplingParams, TaHEngine
    from transformers import AutoTokenizer
    records = load_references(args.references)
    train, _ = problem_split(records, 42, 0.1)
    pool = [r for r, t in zip(records, train) if t]
    random.Random(args.seed).shuffle(pool)
    chosen = pool[:args.problems]
    config = yaml.safe_load(args.config.read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    stop = {tokenizer.convert_tokens_to_ids(t) for t in ('<|im_end|>', '<|endoftext|>')}
    done = set()
    if args.output.exists():
        done = {json.loads(line)['id'] for line in args.output.read_text().splitlines() if line.strip()}
    meta_path = args.output.with_suffix(args.output.suffix + '.json')
    if meta_path.exists():
        dropped = json.loads(meta_path.read_text())['summary'].get('dropped_ids', [])
        done |= set(dropped)
    else:
        dropped = []
    todo = [(i, r) for i, r in enumerate(chosen) if r['id'] not in done]
    print(json.dumps(dict(chosen=len(chosen), done=len(chosen) - len(todo))), flush=True)
    engine = TaHEngine(str(args.model), config_override=config, max_batch_size=args.batch_size)
    sampling = SamplingParams(temperature=config['temperature'], top_k=config['top_k'], top_p=config['top_p'],
                              min_p=config.get('min_p', 0.0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for b in range(0, len(todo), args.block):
        block = todo[b:b + args.block]
        prompts = [tokenizer.apply_chat_template([dict(role='user', content=r['question'])], tokenize=False,
                                                 add_generation_prompt=True) for _, r in block]
        requests = [Request(prompt, max_new_tokens=args.max_new_tokens, seed=args.seed + i)
                    for prompt, (i, _) in zip(prompts, block)]
        results = engine.generate(requests, sampling)
        lines = []
        for (_, record), result in zip(block, results):
            ids = list(result.token_ids)
            while ids and ids[-1] in stop:
                ids.pop()
            text = tokenizer.decode(ids, skip_special_tokens=False)
            n = len(tokenizer.encode(text, add_special_tokens=False))
            if not ids or n > args.max_new_tokens:
                dropped.append(record['id'])
                continue
            passes = result.generated_pass_counts
            lines.append(json.dumps(dict(id=record['id'], question=record['question'], reference=text,
                                         reference_tokens=n, source=f"onpolicy:{record.get('source', '')}",
                                         finish_reason=result.finish_reason,
                                         two_pass_fraction=sum(c >= 2 for c in passes) / max(1, len(passes)))))
        with args.output.open('a') as stream:
            stream.write(''.join(line + '\n' for line in lines))
        written = [json.loads(line) for line in args.output.read_text().splitlines() if line.strip()]
        summary = dict(problems=len(written), dropped=len(dropped), dropped_ids=dropped,
                       truncated=sum(r['finish_reason'] == 'length' for r in written),
                       mean_tokens=sum(r['reference_tokens'] for r in written) / max(1, len(written)),
                       two_pass_fraction=sum(r['two_pass_fraction'] * r['reference_tokens'] for r in written)
                       / max(1, sum(r['reference_tokens'] for r in written)))
        meta_path.write_text(json.dumps(dict(settings=dict(vars(args), references=str(args.references),
                                                           model=str(args.model), config=str(args.config),
                                                           output=str(args.output)),
                                             summary=summary), indent=2))
        rate = (b + len(block)) / (time.time() - start)
        print(json.dumps(dict(done=b + len(block), of=len(todo), per_minute=round(60 * rate, 1),
                              **{k: v for k, v in summary.items() if k != 'dropped_ids'})), flush=True)
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
