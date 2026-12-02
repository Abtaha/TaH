"""Does subsampling training tokens hurt the bandit router? Uses an existing full cache.

Every variant is evaluated on the same full, unsampled validation tokens with the
train_sweep.py protocol: per-penalty early stopping on matched-budget validation
NLL, then the best penalty. Features stay float16 in memory; each batch is cast
to float32 inside BanditRouter.forward.

Variants (training rows only):
  full     all training tokens; --seeds are training seeds
  uniform  keep each token with probability --rate; --seeds are sampling seeds
  problems keep all tokens of a random --rate fraction of training problems (same row
           budget as uniform at that rate, fewer distinct problems); --seeds are sampling seeds
  smart    keep every token where imitation continued or |loss_STOP - loss_CONTINUE|
           is in the top --top-fraction, plus a uniform sample of the rest so the
           expected kept fraction is --rate; sampled rows get weight 1/p so the
           weighted objective is unbiased for the full objective
"""
import argparse
import copy
import json
from pathlib import Path
import time

import torch

from .core import BanditRouter, calibrate_budget, problem_split, row_table
from .run import metrics


def objective(logits, losses, penalty, weights):
    reward = losses[:, 0] - losses[:, 1] - penalty
    if weights is None:
        return -(logits.sigmoid() * reward).mean()
    return -(logits.sigmoid() * reward * weights).sum() / weights.sum()


@torch.no_grad()
def scores_for(router, states, batch_size=8192):
    return torch.cat([router(chunk) for chunk in states.split(batch_size)])


def normalization(states):
    total = torch.zeros(states.shape[1], dtype=torch.float64)
    squares = torch.zeros_like(total)
    for chunk in states.split(65536):
        chunk = chunk.double()
        total += chunk.sum(0)
        squares += (chunk * chunk).sum(0)
    mean = total / len(states)
    std = (squares / len(states) - mean * mean).clamp_min(0).sqrt()
    return mean.float(), std.float().clamp_min(1e-5)


def select_rows(variant, rate, seed, losses, imitation, top_fraction, problem_index=None):
    n = len(losses)
    if variant == "full":
        return torch.arange(n), None, {}
    generator = torch.Generator().manual_seed(seed)
    if variant == "problems":
        count = int(problem_index.max()) + 1
        chosen = torch.randperm(count, generator=generator)[:max(1, round(rate * count))]
        keep = torch.isin(problem_index, chosen)
        return keep.nonzero().squeeze(1), None, {"kept_fraction": float(keep.float().mean()),
                                                 "problems_used": len(chosen), "problems_total": count}
    if variant == "uniform":
        keep = torch.rand(n, generator=generator) < rate
        return keep.nonzero().squeeze(1), None, {"kept_fraction": float(keep.float().mean())}
    gap = (losses[:, 0] - losses[:, 1]).abs()
    cutoff = float(gap.quantile(1 - top_fraction)) if n <= 16_000_000 else float(gap[torch.randperm(n, generator=generator)[:1_000_000]].quantile(1 - top_fraction))
    important = imitation | (gap >= cutoff)
    base = float(important.float().mean())
    if base >= rate:
        raise ValueError(f"Important tokens alone ({base:.4f}) exceed the rate {rate}")
    p = (rate - base) / (1 - base)
    sampled = ~important & (torch.rand(n, generator=generator) < p)
    keep = important | sampled
    index = keep.nonzero().squeeze(1)
    weights = torch.where(important[index], 1.0, 1.0 / p).float()
    return index, weights, {"kept_fraction": float(keep.float().mean()), "important_fraction": base,
                            "gap_cutoff": cutoff, "rest_probability": p, "rest_weight": 1.0 / p}


def quantize_rows(states, fmt, layers=3):
    """Simulate 8-bit storage of training features: quantize, then dequantize to float16.

    Each row's hidden-state block of each layer gets its own absmax scale; the last
    two scalar features (entropy, max probability) stay float16.
    """
    out = torch.empty_like(states)
    width = (states.shape[1] - 2) // layers
    err_num = err_den = 0.0
    for start in range(0, len(states), 65536):
        x = states[start:start + 65536].float()
        hidden = x[:, :-2].reshape(len(x), layers, width)
        scale = hidden.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        if fmt == "int8":
            scale = scale / 127
            q = (hidden / scale).round().clamp(-127, 127) * scale
        elif fmt == "fp8":
            scale = scale / 448
            q = (hidden / scale).to(torch.float8_e4m3fn).float() * scale
        else:
            raise ValueError(fmt)
        y = torch.cat((q.reshape(len(x), -1), x[:, -2:]), 1).half()
        out[start:start + len(x)] = y
        err_num += float(((y.float() - x) ** 2).sum())
        err_den += float((x ** 2).sum())
    return out, (err_num / err_den) ** 0.5


def train_one(train_states, train_losses, weights, val_states, val_losses, target, penalty, args, seed):
    torch.manual_seed(seed)
    router = BanditRouter(train_states.shape[1], args.width)
    mean, scale = normalization(train_states)
    router.mean.copy_(mean)
    router.scale.copy_(scale)
    optimizer = torch.optim.AdamW(router.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_nll, best_epoch, best_state, stale, epoch = float("inf"), 0, None, 0, 0
    for epoch in range(args.epochs + 1):
        if epoch:
            router.train()
            for batch in torch.randperm(len(train_states)).split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                w = None if weights is None else weights[batch]
                objective(router(train_states[batch]), train_losses[batch], penalty, w).backward()
                torch.nn.utils.clip_grad_norm_(router.parameters(), 1.)
                optimizer.step()
        router.eval()
        val_scores = scores_for(router, val_states)
        _, chosen = calibrate_budget(val_scores, val_losses, target, penalty)
        nll = metrics(val_scores.sigmoid(), val_losses, chosen, penalty)["token_nll"]
        if nll < best_nll - 1e-6:
            best_nll, best_epoch, best_state, stale = nll, epoch, copy.deepcopy(router.state_dict()), 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    router.load_state_dict(best_state)
    router.eval()
    val_scores = scores_for(router, val_states)
    at = {}
    for budget in (target, 0.05, 0.1):
        _, chosen = calibrate_budget(val_scores, val_losses, budget, penalty)
        at[f"{budget:.4f}"] = metrics(val_scores.sigmoid(), val_losses, chosen, penalty)["token_nll"]
    return {"penalty": penalty, "best_epoch": best_epoch, "epochs_run": epoch, "nll_at_budget": at,
            "validation_nll": at[f"{target:.4f}"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--variant", choices=["full", "uniform", "smart", "problems"], required=True)
    p.add_argument("--rates", nargs="+", type=float, default=[1.0])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--top-fraction", type=float, default=0.03)
    p.add_argument("--penalties", nargs="+", type=float, default=[0., 0.01, 0.05, 0.1, 0.2])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--weight-decay", type=float, default=0.001)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument("--training-seed", type=int, default=42, help="training seed for sampled variants")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--quantize", choices=["none", "int8", "fp8"], default="none",
                   help="simulate 8-bit storage of training features (validation stays float16)")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    states, losses = cache["features"], cache["action_losses"].float()
    if states.dtype != torch.float16:
        raise ValueError("Expected float16 features")
    train_problems, _ = problem_split(cache["problems"], args.split_seed, args.validation_fraction)
    train_ids = {q["id"] for q, keep in zip(cache["problems"], train_problems) if keep}
    table = row_table(cache)
    problem_all = table["problem"].long()
    train_mask = train_problems[problem_all]
    imitation_all = table["imitation_depth"] == 2
    train_states, val_states = states[train_mask], states[~train_mask]
    train_losses, val_losses = losses[train_mask], losses[~train_mask]
    train_imitation, val_imitation = imitation_all[train_mask], imitation_all[~train_mask]
    _, train_problem = torch.unique(problem_all[train_mask], return_inverse=True)
    del cache, states
    quant_error = None
    if args.quantize != "none":
        train_states, quant_error = quantize_rows(train_states, args.quantize)
    target = float(val_imitation.float().mean())
    imitation_nll = metrics(val_imitation.float(), val_losses, val_imitation, 0.)["token_nll"]
    _, entropy_chosen = calibrate_budget(val_states[:, -2].float(), val_losses, target, 0.)
    entropy_nll = metrics(entropy_chosen.float(), val_losses, entropy_chosen, 0.)["token_nll"]

    for rate in args.rates:
        for seed in args.seeds:
            name = f"{args.variant}_r{rate:g}_s{seed}" + ("" if args.quantize == "none" else f"_q{args.quantize}")
            out = args.output_dir / f"{name}.json"
            if out.exists():
                print(f"skip {name}", flush=True)
                continue
            start = time.perf_counter()
            index, weights, info = select_rows(args.variant, rate, seed, train_losses, train_imitation,
                                               args.top_fraction, train_problem)
            sub_states, sub_losses = train_states[index], train_losses[index]
            train_seed = seed if args.variant == "full" else args.training_seed
            sweep = [train_one(sub_states, sub_losses, weights, val_states, val_losses, target, penalty, args, train_seed)
                     for penalty in args.penalties]
            best = min(sweep, key=lambda r: r["validation_nll"])
            result = {"variant": args.variant, "rate": rate, "seed": seed, "train_seed": train_seed,
                      "quantize": args.quantize, "quantization_relative_rms_error": quant_error,
                      "train_rows_total": len(train_states), "train_rows_used": len(index), **info,
                      "top_fraction": args.top_fraction if args.variant == "smart" else None,
                      "validation_rows": len(val_states), "target_continue_fraction": target,
                      "imitation_nll": imitation_nll, "entropy_nll": entropy_nll,
                      "selected_penalty": best["penalty"], "selected_validation_nll": best["validation_nll"],
                      "sweep": sweep, "seconds": time.perf_counter() - start}
            out.write_text(json.dumps(result, indent=2))
            print(json.dumps({k: result[k] for k in ("variant", "rate", "seed", "train_rows_used",
                              "selected_penalty", "selected_validation_nll", "seconds")}), flush=True)


if __name__ == "__main__":
    main()