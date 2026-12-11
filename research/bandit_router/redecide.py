"""Alternating round, step 0: re-derive a LoRA data file's decision history with another decider.

`lora_second_pass.py data` stores, per problem, the depths (1 or 2 passes per input position) the collection's
decider chose on that text. To train the second-pass adapter on the tokens a *new* decider sends to a second
pass, this teacher-forces prompt + answer through MODEL (engine `forward_chunk`, native decisions at
THRESHOLD) and replaces `depths` with its `iter_count`. The decider reads first-pass states only, and first
passes attend only to first-pass K/V, so the decisions on a fixed text do not depend on the history; the
adapter in MODEL does not change them either.

Writes OUTPUT (same format as the input data file, plus `redecide` settings) and prints, over answer positions,
the share with two passes under the old and new depths and their agreement.

  python -m research.bandit_router.redecide --data DATA.pt --model MODEL --threshold T --output NEW.pt
`--check N` recomputes the first N problems and only reports agreement with the stored depths (run it with
the collection's own model and threshold: agreement should be ~100%).
"""
import argparse
import json
from pathlib import Path

import torch


def decisions(model, pool, tokens, chunk):
    """Depth (1 or 2) for every input position 0..len(tokens)-2."""
    request = pool.create_request(('redecide', len(tokens)), context_limit=len(tokens))
    depths = []
    try:
        for start in range(0, len(tokens) - 1, chunk):
            end = min(start + chunk, len(tokens) - 1)
            output = model.forward_chunk(torch.tensor(tokens[start:end], dtype=torch.long), pool, request, start_position=start)
            depths += output.iter_count.tolist()
    finally:
        pool.release(request)
    return depths


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--threshold', type=float, required=True, help='decider threshold (bfloat16 value as in eval.yaml)')
    p.add_argument('--output', type=Path)
    p.add_argument('--check', type=int)
    p.add_argument('--chunk', type=int, default=512)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    from tah.engine.kv_cache import SlotPool
    from tah.engine.model import EagerTaHModel
    data = torch.load(args.data, weights_only=False)
    problems = data['problems'][:args.check] if args.check else data['problems']
    model = EagerTaHModel.from_pretrained(str(args.model), device=args.device).eval().requires_grad_(False)
    (model.eval_iter_decider or model.iter_decider).threshold.data.fill_(args.threshold)
    cfg = model.config
    longest = max(len(q['prompt']) + len(q['reference']) for q in problems)
    pool = SlotPool(2 * longest, cfg['num_hidden_layers'], cfg['num_key_value_heads'], cfg['head_dim'],
                    model.max_iter, device=model.device, dtype=model.dtype)
    old2 = new2 = same = total = 0
    out = []
    with torch.inference_mode():
        for i, q in enumerate(problems):
            depths = decisions(model, pool, q['prompt'] + q['reference'], args.chunk)
            if len(depths) != len(q['depths']):
                raise AssertionError(f"{q['id']}: {len(depths)} depths, stored {len(q['depths'])}")
            answer = slice(len(q['prompt']) - 1, None)
            a, b = q['depths'][answer], depths[answer]
            old2 += sum(d == 2 for d in a); new2 += sum(d == 2 for d in b)
            same += sum(x == y for x, y in zip(a, b)); total += len(a)
            out.append(dict(q, depths=depths))
            if i % 500 == 0:
                print(json.dumps(dict(done=i, of=len(problems))), flush=True)
    summary = dict(problems=len(problems), answer_positions=total, two_pass_share_old=old2 / total,
                   two_pass_share_new=new2 / total, agreement=same / total)
    print(json.dumps(summary), flush=True)
    if args.check:
        return
    torch.save(dict(data, problems=out, redecide=dict(source=str(args.data), model=str(args.model),
                                                       threshold=args.threshold, summary=summary)), args.output)


if __name__ == '__main__':
    main()
