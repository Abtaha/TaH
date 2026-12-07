"""How much do the router's second-pass decisions overlap with the entropy rule's? (offline, held-out pack)

On the sampled rows of a packed held-out set (as `second_pass_analysis.py`), at several shares of tokens with a
second pass, both rules pick the same number of tokens: the router its highest scores, the entropy rule the
tokens with the highest depth-1 entropy. Per share:

- overlap: share of the router's tokens that the entropy rule also picks (both pick k tokens, so it is symmetric);
- loss with each rule (mean reference-token loss over all rows, depth 2 on the picked tokens), as `evaluate_v2`;
- the tokens only one rule picks: count, mean gain of the second pass there (loss after one pass minus after two,
  reference and teacher loss) and how often it helps. Shared tokens contribute the same to both rules, so the
  difference between the two rules comes from these tokens only.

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


def gains(losses, mask):
    g = losses[mask, 0] - losses[mask, 1]
    return {'mean_gain_nats': float(g.mean()) if mask.any() else None,
            'helped': float((g > 0).float().mean()) if mask.any() else None}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help="pack_v2 output with part 'all'")
    p.add_argument('--router', type=Path, required=True, help='train_v2 checkpoint (the selected router)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shares', type=float, nargs='+', default=[0.05, 0.10, 0.20, 0.30])
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--block-rows', type=int, default=16384)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    part = Part(args.data, 'all')
    index = part.scalar_index
    checkpoint = torch.load(args.router, map_location='cpu', weights_only=True)
    router = router_v2_from_checkpoint(checkpoint).eval()
    part.check_spec(checkpoint['inputs'])
    reference = part.losses('reference').float()
    teacher = part.losses('teacher').float()
    entropy = part.row_field('scalars').float()[:, index['entropy_1']]
    decider = part.row_field('imitation_depth') == 2
    scores = scores_for(router, part, checkpoint['inputs'], args.block_rows, 4096)
    shares = [float(decider.float().mean())] + args.shares
    results = []
    for share in shares:
        r, e = top_k(scores, share), top_k(entropy, share)
        both, r_only, e_only = r & e, r & ~e, e & ~r

        def loss(mask, losses=reference):
            return float(torch.where(mask, losses[:, 1], losses[:, 0]).mean())

        results.append({
            'share': share, 'picked': int(r.sum()),
            'overlap_router_entropy': float(both.sum() / max(1, r.sum())),
            'overlap_router_decider': float((r & decider).sum() / max(1, r.sum())) if share == shares[0] else None,
            'loss': {'router': loss(r), 'entropy': loss(e), 'one_pass': loss(torch.zeros_like(r))},
            'teacher_loss': {'router': loss(r, teacher), 'entropy': loss(e, teacher)},
            'router_only': {'tokens': int(r_only.sum()), 'reference': gains(reference, r_only),
                            'teacher': gains(teacher, r_only),
                            'mean_entropy': float(entropy[r_only].mean()) if r_only.any() else None},
            'entropy_only': {'tokens': int(e_only.sum()), 'reference': gains(reference, e_only),
                             'teacher': gains(teacher, e_only),
                             'mean_entropy': float(entropy[e_only].mean()) if e_only.any() else None},
            'both': {'tokens': int(both.sum()), 'reference': gains(reference, both)}})
    result = {'data': str(args.data), 'router': str(args.router), 'problems': len(part.problems),
              'rows': len(scores), 'first_share_is_decider_share': True, 'shares': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for s in results:
        print(json.dumps({k: s[k] for k in ('share', 'overlap_router_entropy', 'loss')}
                         | {'router_only_gain': s['router_only']['reference']['mean_gain_nats'],
                            'entropy_only_gain': s['entropy_only']['reference']['mean_gain_nats']}))


if __name__ == '__main__':
    main()
