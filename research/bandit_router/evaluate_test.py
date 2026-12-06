"""Score trained routers on a held-out cache: fixed validation thresholds, matched budgets, oracle ceiling.

The routers, their thresholds and the penalty sweep come from a finished `train_sweep`
directory and are not changed. Two ways of setting each router's continuation rate:

- fixed: the logit/entropy thresholds calibrated on validation, applied as they are
  (what deployment would do; the realized rate can drift from the target);
- matched: the top k rows by score, k = round(budget x rows), ties by row order
  (pure ranking quality at exactly equal compute; uses no test losses).

The oracle continues on the k rows with the largest loss reduction: an upper bound for
any router that sees one token at a time on these fixed histories.

Primary comparison, fixed before looking at test data: the selected router against the
checkpoint's own (imitation) decider, matched at imitation's continuation rate on the
evaluated rows; per-problem bootstrap of the NLL difference.

`--split validation` evaluates the training run's own validation problems instead; the
fixed-threshold results must then reproduce the saved reports (a built-in check).
"""
import argparse
import json
from pathlib import Path

import torch

from .core import FeatureStore, router_from_checkpoint, row_table


def nll(losses, mask):
    return torch.where(mask, losses[:, 1], losses[:, 0])


def top_k(scores, fraction):
    """Mask of the round(fraction x n) highest scores; equal scores keep row order."""
    k = round(fraction * len(scores))
    mask = torch.zeros(len(scores), dtype=torch.bool)
    mask[torch.argsort(scores, descending=True, stable=True)[:k]] = True
    return mask


def summary(losses, mask):
    return {"continue_fraction": float(mask.float().mean()), "token_nll": float(nll(losses, mask).mean())}


def paired(losses, baseline, candidate, row_problem, samples, seed):
    """Candidate minus baseline: token NLL difference, per-problem counts and bootstrap interval."""
    a, b = nll(losses, baseline), nll(losses, candidate)
    problems = int(row_problem.max()) + 1 if len(row_problem) else 0
    gain = torch.zeros(problems, dtype=torch.float64).index_add_(0, row_problem, (a - b).double())
    tokens = torch.zeros(problems, dtype=torch.float64).index_add_(0, row_problem, torch.ones(len(a), dtype=torch.float64))
    present = tokens > 0
    gain, tokens = gain[present], tokens[present]
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randint(len(gain), (samples, len(gain)), generator=generator)
    bootstrap = gain[draws].sum(1) / tokens[draws].sum(1)
    low, high = torch.quantile(bootstrap, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return {"baseline_nll": float(a.mean()), "candidate_nll": float(b.mean()),
            "nll_gain": float((a - b).mean()), "relative_nll_reduction_percent": float((a.mean() - b.mean()) / a.mean() * 100),
            "problem_bootstrap_nll_gain_95_interval": [low, high],
            "problems_improved": int((gain > 1e-6).sum()), "problems_worsened": int((gain < -1e-6).sum()),
            "problems_tied": int((gain.abs() <= 1e-6).sum())}


def load_router(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return router_from_checkpoint(checkpoint), checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--training-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=("all", "validation"), default="all",
                   help="all: every row of --cache (a held-out set); validation: the training run's validation problems")
    p.add_argument("--budgets", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mmap", action="store_true", help="memory-map --cache instead of loading it into RAM")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads((args.training_dir / "config.json").read_text())
    summary_path = args.training_dir / "summary.json"
    sweep = json.loads(summary_path.read_text())
    # Same batch geometry and thread count as training: thresholds lie exactly on observed scores.
    torch.set_num_threads(config["training"]["threads"])
    batch_size = config["training"]["batch_size"]
    cache = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=args.mmap)
    table = row_table(cache)
    problem_ids = [q["id"] for q in cache["problems"]]
    if args.split == "validation":
        keep = set(config["validation_problem_ids"])
    else:
        keep = set(problem_ids)
        overlap = keep & set(config["train_problem_ids"] + config["validation_problem_ids"])
        if overlap:
            raise ValueError(f"{len(overlap)} problems of --cache were used in training, e.g. {sorted(overlap)[:3]}")
    selected_problem = torch.tensor([pid in keep for pid in problem_ids])
    rows = selected_problem[table["problem"].long()].nonzero().squeeze(1)
    # Problem numbers renumbered densely over the evaluated problems (for the bootstrap).
    dense = torch.cumsum(selected_problem.long(), 0) - 1
    row_problem = dense[table["problem"].long()[rows]]
    losses = cache["action_losses"][rows].float()
    states = FeatureStore(cache)[rows]
    imitation = (table["imitation_depth"] == 2)[rows]
    entropy = states[:, -2].float()
    oracle_score = losses[:, 0] - losses[:, 1]
    target = float(imitation.float().mean())
    budgets = sorted(set(args.budgets) | {target})
    # Settings that change what a feature row or a loss means must match the training cache.
    same = ("backend", "model", "checkpoint_sha256", "imitation_threshold", "history_policy", "loss2",
            "hidden_layers", "hidden_size", "feature_order")

    routers = {}
    for report in sweep["sweep"]:
        name = f"lambda_{report['penalty']:g}"
        router, checkpoint = load_router(args.training_dir / f"{name}.pt")
        differ = [k for k in same if checkpoint["cache_metadata"].get(k) != cache["metadata"].get(k)]
        if differ:
            raise ValueError(f"--cache differs from the training cache in {differ}")
        with torch.inference_mode():
            scores = torch.cat([router(x) for x in states.split(batch_size)])
        routers[report["penalty"]] = (scores, checkpoint, report)

    selected_penalty = sweep["selected_penalty"]
    selected_report = routers[selected_penalty][2]
    result = {
        "cache": str(args.cache), "training_dir": str(args.training_dir), "split": args.split,
        "problems": len(keep), "rows": len(rows), "imitation_continue_fraction": target,
        "selected_penalty": selected_penalty,
        "primary": "selected router vs imitation, matched at imitation's continuation rate on these rows",
        "baselines": {"always_1": summary(losses, torch.zeros_like(imitation)),
                      "always_2": summary(losses, torch.ones_like(imitation)),
                      "imitation": summary(losses, imitation),
                      "oracle_unconstrained": summary(losses, oracle_score > 0)},
        "fixed_thresholds": {}, "matched": {}, "reproduced_saved_reports": None,
    }

    # Fixed validation thresholds (deployment view).
    fixed = {"entropy_at_imitation_budget": summary(losses, entropy > float(selected_report["entropy_threshold"]))}
    for point in selected_report["budget_curve"]:
        fixed[f"entropy_at_{point['target_continue_fraction']:g}"] = summary(
            losses, entropy > float(point["entropy_threshold"]))
    for penalty, (scores, checkpoint, report) in routers.items():
        fixed[f"bandit_lambda_{penalty:g}_at_imitation_budget"] = summary(losses, scores > checkpoint["logit_threshold"])
        for point in report["budget_curve"]:
            fixed[f"bandit_lambda_{penalty:g}_at_{point['target_continue_fraction']:g}"] = summary(
                losses, scores > float(point["logit_threshold"]))
    result["fixed_thresholds"] = fixed

    if args.split == "validation":
        for penalty, (scores, checkpoint, report) in routers.items():
            got = fixed[f"bandit_lambda_{penalty:g}_at_imitation_budget"]
            want = report["validation"]["bandit"]
            if abs(got["token_nll"] - want["token_nll"]) > 1e-6 or abs(got["continue_fraction"] - want["continue_fraction"]) > 1e-8:
                raise AssertionError(f"lambda {penalty}: {got} does not reproduce the saved report {want}")
        result["reproduced_saved_reports"] = True

    # Matched budgets (ranking view) and the oracle ceiling.
    for budget in budgets:
        label = "imitation_budget" if budget == target else f"{budget:g}"
        point = {"oracle": summary(losses, top_k(oracle_score, budget)),
                 "entropy": summary(losses, top_k(entropy, budget))}
        for penalty, (scores, _, _) in routers.items():
            point[f"bandit_lambda_{penalty:g}"] = summary(losses, top_k(scores, budget))
        result["matched"][label] = {"budget": budget, **point}

    selected_scores = routers[selected_penalty][0]
    result["comparisons"] = {
        "primary_selected_vs_imitation_matched": paired(
            losses, imitation, top_k(selected_scores, target), row_problem, args.bootstrap, args.seed),
        "selected_vs_imitation_fixed_threshold": paired(
            losses, imitation, selected_scores > routers[selected_penalty][1]["logit_threshold"],
            row_problem, args.bootstrap, args.seed),
        "selected_vs_entropy_matched": paired(
            losses, top_k(entropy, target), top_k(selected_scores, target), row_problem, args.bootstrap, args.seed),
        "oracle_vs_imitation_matched": paired(
            losses, imitation, top_k(oracle_score, target), row_problem, args.bootstrap, args.seed),
    }
    for penalty, (scores, _, _) in routers.items():
        if penalty != selected_penalty:
            result["comparisons"][f"secondary_lambda_{penalty:g}_vs_imitation_matched"] = paired(
                losses, imitation, top_k(scores, target), row_problem, args.bootstrap, args.seed)
    result["note"] = ("Local next-token NLL on fixed imitation histories (teacher forcing), not answer accuracy. "
                      "The oracle uses the reference target and cannot run at inference.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("split", "problems", "rows", "imitation_continue_fraction",
                                              "baselines", "comparisons", "reproduced_saved_reports")}, indent=2))


if __name__ == "__main__":
    main()
