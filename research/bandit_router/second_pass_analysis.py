"""When does a second pass help? Per-token effect of depth 2 on a packed held-out set (`pack_v2.py --split none`).

Teacher forcing on the reference solutions with the decider's own depth history, as `evaluate_v2.py`. For each
token the pack stores the loss of the reference token after one pass and after two (`action_losses`) and the
probability of the most likely token after each (`top1_prob_1`, `top1_prob_2`). From these, per token:

- gain: loss after one pass minus loss after two (positive = the second pass helped);
- helped / hurt: gain > 0 / gain < 0;
- top-1 after depth d: the reference token is the model's most likely token, i.e. its loss equals
  -log(top1_prob_d) (to `--top1-tolerance` nats, for float rounding);
- right->wrong / wrong->right: top-1 after one pass but not after two, and the reverse.

Reported for every token, for the tokens the decider sends to a second pass, by depth-1 entropy decile (how
uncertain the model is after one pass), and on the sampled rows (which carry the router's inputs) for the
decider, the router, the entropy rule and the teacher oracle at the decider's share of second passes.
Writes `--output` (JSON). CPU only, a few minutes.
"""
import argparse
import json
from pathlib import Path

import torch

from .data_v2 import Part
from .evaluate_test import top_k
from .evaluate_v2 import scores_for
from .router_v2 import router_v2_from_checkpoint


def effect(losses, scalars, index, mask, tolerance):
    l1, l2 = losses[mask, 0], losses[mask, 1]
    right1 = (l1 + scalars[mask, index['top1_prob_1']].log()).abs() < tolerance
    right2 = (l2 + scalars[mask, index['top1_prob_2']].log()).abs() < tolerance
    gain = l1 - l2
    return {'tokens': int(mask.sum()), 'share': float(mask.float().mean()),
            'helped': float((gain > 0).float().mean()), 'hurt': float((gain < 0).float().mean()),
            'mean_gain_nats': float(gain.mean()),
            'top1_after_one_pass': float(right1.float().mean()), 'top1_after_two_passes': float(right2.float().mean()),
            'right_to_wrong': float((right1 & ~right2).float().mean()),
            'wrong_to_right': float((~right1 & right2).float().mean())}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help="pack_v2 output with part 'all'")
    p.add_argument('--router', type=Path, required=True, help='train_v2 checkpoint (the selected router)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--top1-tolerance', type=float, default=0.02)
    p.add_argument('--deciles', type=int, default=10)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--block-rows', type=int, default=16384)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    part = Part(args.data, 'all')
    index, tol = part.scalar_index, args.top1_tolerance

    # Every reference token.
    losses, scalars = part.losses('reference', tokens=True).float(), part.token_field('scalars').float()
    decider = part.token_field('imitation_depth') == 2
    everything = torch.ones_like(decider)
    entropy = scalars[:, index['entropy_1']]
    edges = torch.quantile(entropy[::max(1, len(entropy) // 1_000_000)].double(),
                           torch.linspace(0, 1, args.deciles + 1, dtype=torch.double)).float()
    bins = torch.bucketize(entropy.contiguous(), edges[1:-1].contiguous(), right=True)
    deciles = [dict(decile=i + 1, entropy_from=float(edges[i]), entropy_to=float(edges[i + 1]),
                    decider_share=float(decider[bins == i].float().mean()),
                    **effect(losses, scalars, index, bins == i, tol)) for i in range(args.deciles)]
    tokens = {'every_token': effect(losses, scalars, index, everything, tol),
              'decider_second_pass': effect(losses, scalars, index, decider, tol),
              'entropy_deciles': deciles}

    # Sampled rows: the same comparison for each rule at the decider's share.
    checkpoint = torch.load(args.router, map_location='cpu', weights_only=True)
    router = router_v2_from_checkpoint(checkpoint).eval()
    part.check_spec(checkpoint['inputs'])
    r_losses = part.losses('reference').float()
    r_scalars = part.row_field('scalars').float()
    r_decider = part.row_field('imitation_depth') == 2
    budget = float(r_decider.float().mean())
    scores = scores_for(router, part, checkpoint['inputs'], args.block_rows, 4096)
    teacher = part.losses('teacher').float()
    rules = {'decider': r_decider, 'router': top_k(scores, budget),
             'entropy': top_k(r_scalars[:, index['entropy_1']], budget),
             'teacher_oracle': top_k(teacher[:, 0] - teacher[:, 1], budget)}
    rows = {'budget': budget, 'rows': len(r_decider),
            'rules': {name: effect(r_losses, r_scalars, index, mask, tol) for name, mask in rules.items()},
            'router_and_decider_overlap': float((rules['router'] & r_decider).sum() / max(1, r_decider.sum()))}

    result = {'data': str(args.data), 'router': str(args.router), 'problems': len(part.problems),
              'top1_tolerance_nats': tol, 'tokens': tokens, 'sampled_rows': rows,
              'note': 'Teacher forcing on reference solutions with the decider depth history; the second pass is '
                      'applied to one token at a time, earlier depths fixed.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('problems',)} | {'every': tokens['every_token'],
                     'decider': tokens['decider_second_pass'], 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
