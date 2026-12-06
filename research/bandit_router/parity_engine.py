"""Engine parity of an exported router checkpoint: GPU (bf16) decisions vs the offline router.

The exported checkpoint (`export_decider.py`) runs the router as the engine's own decider, in
bfloat16. This check runs the engine on a few held-out problems and compares, token by token,
its second-pass decisions with the offline float32 router and with the bfloat16 CPU replica of
the exported decider (`export_decider.bf16_decider`), on the same histories.

    1. subset:  first N problems of a references file
    2. engine_run collect --model <exported checkpoint> --imitation-threshold <threshold>
                --keep-mode all ... on that subset (GPU, minutes)
    3. compare: read the collection shards, recompute the offline decisions, write JSON

The collection stores, per sampled row, the depth-1 features of the decider layers and the
top-100 logits (the decider's inputs), the engine's decider logit and the engine's depth choice.
"""
import argparse
import json
from pathlib import Path

import torch

DECIDER_LAYERS = (0, 7, 13, 20, 26)


def subset(args):
    lines = [l for l in args.references.read_text().splitlines() if l.strip()][:args.problems]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines) + '\n')
    print(f'{len(lines)} problems -> {args.output}')


@torch.no_grad()
def compare(args):
    from .engine_batch_v2 import SCALARS
    from .engine_run import shard_path
    from .export_decider import bf16_decider
    from .router_v2 import router_v2_from_checkpoint

    checkpoint = torch.load(args.router, map_location='cpu', weights_only=True)
    router = router_v2_from_checkpoint(checkpoint).eval()
    payload = torch.load(args.base_model / 'iter_decider.bin', map_location='cpu', weights_only=True)
    replica = bf16_decider(checkpoint, payload)
    column = {name: i for i, name in enumerate(SCALARS)}
    engine_raw, offline_raw, replica_p, engine_continue = [], [], [], []
    records = [json.loads(l) for l in args.references.read_text().splitlines() if l.strip()]
    for record in records:
        shard = torch.load(shard_path(args.run_dir, record['id']), map_location='cpu', weights_only=True)
        layers, hidden = shard['metadata']['feature_layers'], shard['metadata']['hidden_size']
        index = [r['reference_index'] for r in shard['rows']]
        features = shard['features']
        x = torch.cat([features[:, layers.index(l) * hidden:(layers.index(l) + 1) * hidden] for l in DECIDER_LAYERS]
                      + [shard['token_topk_logits'][index]], 1)
        offline_raw.append(router(x.float()))
        h = x[:, :len(DECIDER_LAYERS) * hidden].reshape(len(x), len(DECIDER_LAYERS), hidden).to(torch.bfloat16)
        _, _, p = replica(x[:, len(DECIDER_LAYERS) * hidden:].to(torch.bfloat16), 1, h,
                          hidden_indices=torch.arange(len(DECIDER_LAYERS)))
        replica_p.append(p)
        engine_raw.append(shard['token_scalars'][index, column['decider_logit']])
        prompt = len(shard['problem']['prompt_token_ids'])
        depths = torch.tensor(shard['problem']['imitation_history_depths'][prompt - 1:])[index]
        engine_continue.append(depths == 2)
    e, o, rp, d = map(torch.cat, (engine_raw, offline_raw, replica_p, engine_continue))
    t = args.threshold
    result = dict(
        run_dir=str(args.run_dir), references=str(args.references), router=str(args.router), threshold=t,
        problems=len(records), tokens=len(e), engine_continue_fraction=float(d.float().mean()),
        engine_vs_float32_raw_max_abs=float((e - o).abs().max()), engine_vs_float32_raw_mean_abs=float((e - o).abs().mean()),
        disagreement_vs_float32_percent=100 * float((d != (o.sigmoid() > t)).float().mean()),
        disagreement_vs_bf16_replica_percent=100 * float((d != (rp > t)).float().mean()),
        engine_decision_matches_own_logit=float((d == (e.sigmoid() > t)).float().mean()))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('subset', help='write the first N problems of a references file')
    s.add_argument('--references', type=Path, required=True)
    s.add_argument('--problems', type=int, default=16)
    s.add_argument('--output', type=Path, required=True)
    s.set_defaults(func=subset)
    c = sub.add_parser('compare', help='compare engine decisions of a collection run with the offline router')
    c.add_argument('--run-dir', type=Path, required=True, help='engine_run collect output of the exported checkpoint')
    c.add_argument('--references', type=Path, required=True, help='the references the run collected')
    c.add_argument('--router', type=Path, required=True, help='train_v2 checkpoint that was exported')
    c.add_argument('--base-model', type=Path, default=Path('models/TaH-plus-0.6B'))
    c.add_argument('--threshold', type=float, required=True, help='bf16 threshold of the exported checkpoint')
    c.add_argument('--output', type=Path, help='JSON result')
    c.set_defaults(func=compare)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
