"""Export a decider-shaped train_v2 router as a TaH checkpoint: the base checkpoint with new decider weights.

The router (`train_v2 --router decider`) has exactly the checkpoint decider's architecture and
inputs, so generation needs no new code: the engine and the harness load it like any TaH
checkpoint. The output directory links every file of the base checkpoint except
`iter_decider.bin` (the router's weights) and `tah_config.json` (the new threshold).

The engine computes the decider in bfloat16 and continues when `sigmoid(raw) > threshold`, with
both sides in bfloat16. The threshold is therefore calibrated on a bfloat16 replica of the
decider (CPU) over the training run's validation rows: the bfloat16 value whose continuation rate
is closest to imitation's on those rows (the matched budget). `export.json` records the
threshold, the rates and the token NLL at it (validation, and the held-out set if given), and the
agreement between the float32 router and its bfloat16 replica.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch

from .data_v2 import Part
from .router_v2 import router_v2_from_checkpoint


def bf16_decider(checkpoint, payload):
    from tah.engine.decider import MLPIterDecider
    decider = MLPIterDecider(**payload['init_args'], dtype=torch.bfloat16).eval()
    state = {k[len('net.'):]: v for k, v in checkpoint['state_dict'].items() if k.startswith('net.')}
    decider.load_state_dict({k: v.to(torch.bfloat16) for k, v in state.items()})
    return decider


@torch.no_grad()
def scores(part, spec, decider, router, block_rows=16384, batch=4096):
    """bf16 probabilities (engine-style) and float32 router logits for every row of a part."""
    layers = len(spec['layers'])
    hidden_size = part.metadata['hidden_size']
    index = torch.arange(layers)
    probability, raw32 = [], []
    for start, end in part.blocks(block_rows):
        x = part.inputs(spec, start, end)
        for chunk in x.split(batch):
            hidden = chunk[:, :layers * hidden_size].reshape(len(chunk), layers, hidden_size).to(torch.bfloat16)
            top = chunk[:, layers * hidden_size:].to(torch.bfloat16)
            _, _, p = decider(top, 1, hidden, hidden_indices=index)
            probability.append(p)
            raw32.append(router(chunk.float()))
    return torch.cat(probability), torch.cat(raw32)


def rate_and_nll(probability, threshold, losses):
    chosen = probability > threshold
    return dict(continue_fraction=float(chosen.float().mean()),
                token_nll=float(torch.where(chosen, losses[:, 1], losses[:, 0]).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--router', type=Path, required=True, help='train_v2 checkpoint of a decider-shaped router')
    p.add_argument('--data', type=Path, required=True, help='pack_v2 output the router was trained on (validation part)')
    p.add_argument('--base-model', type=Path, default=Path('models/TaH-plus-0.6B'))
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--held-out', type=Path, help='pack_v2 --split none output: report rate and NLL at the threshold')
    p.add_argument('--threads', type=int, default=8)
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.router, map_location='cpu', weights_only=True)
    if checkpoint.get('router') != 'decider':
        raise ValueError('only decider-shaped routers can be exported as a checkpoint decider')
    payload = torch.load(args.base_model / 'iter_decider.bin', map_location='cpu', weights_only=True)
    decider = bf16_decider(checkpoint, payload)
    router = router_v2_from_checkpoint(checkpoint)
    spec = checkpoint['inputs']

    val = Part(args.data, 'validation')
    target = float((val.row_field('imitation_depth') == 2).float().mean())
    probability, raw32 = scores(val, spec, decider, router)
    # bf16 values seen; continue iff probability > threshold, so rate(c) = share of rows above c.
    candidates, counts = torch.unique(probability, sorted=True, return_counts=True)
    rates = (len(probability) - counts.cumsum(0)).double() / len(probability)
    threshold = candidates[(rates - target).abs().argmin()]
    float_decision = raw32 > checkpoint['logit_threshold']
    report = dict(router=str(args.router), base_model=str(args.base_model), threshold=float(threshold),
                  threshold_dtype='bfloat16', router_logit_threshold=checkpoint['logit_threshold'],
                  imitation_continue_fraction_validation=target,
                  validation=rate_and_nll(probability, threshold, val.losses('reference')),
                  validation_imitation=rate_and_nll((val.row_field('imitation_depth') == 2).float(), 0.5,
                                                    val.losses('reference')),
                  bf16_vs_float32=dict(
                      max_abs_probability_difference=float((probability.float() - raw32.sigmoid()).abs().max()),
                      decision_disagreement=float(((probability > threshold) != float_decision).float().mean())))
    if args.held_out:
        held = Part(args.held_out, 'all')
        probability_h, _ = scores(held, spec, decider, router)
        report['held_out'] = rate_and_nll(probability_h, threshold, held.losses('reference'))
        report['held_out_imitation'] = rate_and_nll((held.row_field('imitation_depth') == 2).float(), 0.5,
                                                    held.losses('reference'))

    work = args.output_dir.with_name(args.output_dir.name + '.tmp')
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for item in args.base_model.iterdir():
        if item.name not in ('iter_decider.bin', 'tah_config.json'):
            os.symlink(item.resolve(), work / item.name)
    state = {k[len('net.'):]: v.to(torch.bfloat16) for k, v in checkpoint['state_dict'].items() if k.startswith('net.')}
    state['threshold'] = threshold.to(torch.bfloat16)
    torch.save(dict(payload, state_dict=state), work / 'iter_decider.bin')
    config = json.loads((args.base_model / 'tah_config.json').read_text())
    config['iter_decider_kwargs']['threshold'] = float(threshold)
    (work / 'tah_config.json').write_text(json.dumps(config, indent=2))
    (work / 'export.json').write_text(json.dumps(report, indent=2))
    work.rename(args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
