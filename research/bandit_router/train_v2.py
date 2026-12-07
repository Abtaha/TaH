"""Train routers on packed v2 data (`pack_v2.py`), streaming the train rows from disk.

Like `train_sweep` (bandit objective -sigmoid(s) * (loss_stop - loss_continue - penalty),
checkpoint and threshold chosen on validation at imitation's continuation rate), with:

- inputs chosen by `--inputs` (data_v2.PRESETS: v1, decider, all, scalars) and `--layers`;
- `--reward reference` (the one reference token, as v1) or `teacher` (teacher-expected
  losses: less noisy). Selection and reports always use the reference-token NLL, the
  reported metric; teacher-expected NLL is reported next to it;
- `--router bandit` (core.BanditRouter, inputs standardized) or `decider` (the checkpoint
  decider's architecture on its own inputs), `--init decider` starting from its weights;
- streaming: each epoch reads the (pre-shuffled) train rows in `--block-rows` blocks in a
  random block order, shuffling rows within a block. Validation rows are streamed too.

Validation reports add two ceilings at every budget: the reference oracle (largest
reference-token gain; uses the answer) and the teacher oracle (largest teacher-expected
gain), both scored on the reference NLL.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from .core import calibrate_budget
from .data_v2 import Part, input_dim, input_spec, normalization
from .evaluate_test import top_k
from .router_v2 import build_router, decider_settings, describe
from .run import metrics
from .train_sweep import weighted_bandit_loss


def objective_loss(objective, logits, action_losses, penalty, weights):
    """'bandit': -sigmoid(s) * reward, as train_sweep. 'logistic': cost-sensitive logistic loss,
    |reward| * BCE(s, reward > 0). Same decision boundary (continue iff expected reward > 0), but
    the gradient does not vanish when the score saturates: with mostly negative rewards the bandit
    objective drives every score to -inf in the first epoch for large routers and then stops
    learning (v1 size sweep, 2026-12-03)."""
    if objective == "bandit":
        return weighted_bandit_loss(logits, action_losses, penalty, weights)
    reward = action_losses[:, 0] - action_losses[:, 1] - penalty
    cost = reward.abs() * (1 if weights is None else weights)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, (reward > 0).float(), reduction="none")
    return (cost * bce).sum() / (len(reward) if weights is None else weights.sum())


def nll(losses, mask):
    return float(torch.where(mask, losses[:, 1], losses[:, 0]).mean())


def point(losses, teacher, mask):
    return {"continue_fraction": float(mask.float().mean()), "token_nll": nll(losses, mask),
            "teacher_nll": nll(teacher, mask)}


@torch.no_grad()
def score_part(router, part, spec, block_rows, batch_size, device):
    out = []
    for start, end in part.blocks(block_rows):
        x = part.inputs(spec, start, end)
        out += [router(chunk.to(device)).float().cpu() for chunk in x.split(batch_size)]
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="pack_v2 output with train and validation parts")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--inputs", default="v1", help="input preset: v1, decider, all, scalars")
    p.add_argument("--layers", type=int, nargs="*", help="override the preset's hidden layers")
    p.add_argument("--router", choices=("bandit", "decider"), default="bandit")
    p.add_argument("--init", choices=("random", "decider"), default="random")
    p.add_argument("--model", type=Path, default=Path("models/TaH-plus-0.6B"), help="checkpoint with iter_decider.bin")
    p.add_argument("--reward", choices=("reference", "teacher"), default="reference")
    p.add_argument("--objective", choices=("bandit", "logistic"), default="bandit",
                   help="bandit: -sigmoid(s)*reward (train_sweep); logistic: |reward|-weighted BCE (does not saturate)")
    p.add_argument("--penalties", nargs="+", type=float, default=[0., 0.05, 0.2])
    p.add_argument("--budgets", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    p.add_argument("--select", choices=("reference", "teacher"), default="reference",
                   help="checkpoint selection: validation reference-token NLL (default) or teacher NLL at the matched budget; "
                        "teacher for on-policy data, whose reference text is the starting router's own sample")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--dropout", type=float, help="bandit: residual-block dropout (default 0); decider: default 0.1")
    p.add_argument("--expansion", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--weight-decay", type=float, default=0.001)
    p.add_argument("--block-rows", type=int, default=16384)
    p.add_argument("--norm-rows", type=int, default=262144, help="train rows (a random sample) for input standardization")
    p.add_argument("--max-train-rows", type=int, help="use only the first N (randomly ordered) train rows")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if min(args.penalties) < 0 or args.epochs < 1 or args.patience < 1:
        raise ValueError("Invalid training settings")
    if args.init == "decider" and args.router != "decider":
        raise ValueError("--init decider needs --router decider")
    torch.set_num_threads(args.threads)
    spec = input_spec(args.inputs, layers=args.layers)
    train, val = Part(args.data, "train"), Part(args.data, "validation")
    train.check_spec(spec)
    n_train = train.rows if args.max_train_rows is None else min(args.max_train_rows, train.rows)
    feature_dim = input_dim(train, spec)
    decider = decider_settings(args.model) if args.router == "decider" else None

    val_ref = val.losses("reference")
    val_teacher = val.losses("teacher")
    imitation = val.row_field("imitation_depth") == 2
    entropy = val.scalar("entropy_1")
    decider_logit = val.scalar("decider_logit")
    target = float(imitation.float().mean())
    weights = train.row_field("weights", 0, n_train).float()
    constant_weights = bool(torch.all(weights == weights[0]))

    config = {"data": str(args.data), "data_manifest": train.manifest["metadata"], "inputs": spec,
              "feature_dim": feature_dim, "train_rows": n_train, "validation_rows": val.rows,
              "train_problem_ids": [q["id"] for q in train.problems],
              "validation_problem_ids": [q["id"] for q in val.problems],
              "imitation_continue_fraction": target,
              "training": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                           if k not in ("data", "output_dir")}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Settings changed; choose a new directory")
    config_path.write_text(json.dumps(config, indent=2))

    mean = scale = None
    if args.router == "bandit":
        mean, scale = normalization(train, spec, min(args.norm_rows, n_train), args.block_rows)
    oracle_ref, oracle_teacher = val_ref[:, 0] - val_ref[:, 1], val_teacher[:, 0] - val_teacher[:, 1]
    budgets = sorted(set(args.budgets) | {target})
    reference_points = {}
    for budget in budgets:
        reference_points[budget] = {
            "imitation_decider_logit": point(val_ref, val_teacher, top_k(decider_logit, budget)),
            "entropy": point(val_ref, val_teacher, top_k(entropy, budget)),
            "oracle_reference": point(val_ref, val_teacher, top_k(oracle_ref, budget)),
            "oracle_teacher": point(val_ref, val_teacher, top_k(oracle_teacher, budget))}
    baselines = {"always_1": point(val_ref, val_teacher, torch.zeros_like(imitation)),
                 "always_2": point(val_ref, val_teacher, torch.ones_like(imitation)),
                 "imitation": point(val_ref, val_teacher, imitation)}

    select_key = "teacher_nll" if args.select == "teacher" else "token_nll"
    select_name = "teacher NLL" if args.select == "teacher" else "reference-token NLL"
    results, start_time = [], time.perf_counter()
    for penalty in args.penalties:
        name = f"lambda_{penalty:g}"
        report_path = args.output_dir / f"{name}.report.json"
        if report_path.exists():
            results.append(json.loads(report_path.read_text()))
            continue
        torch.manual_seed(args.seed)
        dropout = args.dropout if args.dropout is not None else (None if args.router == "decider" else 0.0)
        router = build_router(args.router, feature_dim, spec, width=args.width, depth=args.depth, dropout=dropout,
                              expansion=args.expansion, decider=decider)
        if mean is not None:
            router.mean.copy_(mean)
            router.scale.copy_(scale)
        if args.init == "decider":
            router.load_decider(decider)
        router.to(args.device)
        optimizer = torch.optim.AdamW(router.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        generator = torch.Generator().manual_seed(args.seed)
        curve, best_nll, best_epoch, best_state, stale, warm = [], math.inf, 0, None, 0, None
        for epoch in range(args.epochs + 1):
            running, seen = 0.0, 0
            if epoch:
                router.train()
                for block_start, block_end in train.blocks(args.block_rows, generator):
                    if block_start >= n_train:
                        continue
                    block_end = min(block_end, n_train)
                    x = train.inputs(spec, block_start, block_end)
                    losses = train.losses(args.reward, block_start, block_end)
                    w = None if constant_weights else weights[block_start:block_end]
                    for batch in torch.randperm(len(x), generator=generator).split(args.batch_size):
                        optimizer.zero_grad(set_to_none=True)
                        loss = objective_loss(args.objective, router(x[batch].to(args.device)).float().cpu(), losses[batch],
                                                    penalty, None if w is None else w[batch])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.)
                        optimizer.step()
                        running += float(loss) * len(batch)
                        seen += len(batch)
            router.eval()
            scores = score_part(router, val, spec, args.block_rows, args.batch_size, args.device)
            if epoch == 0 and args.init == "decider":
                diff = (scores - decider_logit).abs()
                warm = {"max_abs_logit_difference": float(diff.max()), "mean_abs_logit_difference": float(diff.mean()),
                        "decision_disagreement_at_imitation_threshold": float(
                            ((scores.sigmoid() > float(train.metadata["imitation_threshold"])) != imitation).float().mean())}
                print(json.dumps({"warm_start_check": warm}), flush=True)
            threshold, chosen = calibrate_budget(scores, val_ref, target, penalty)
            deployed = metrics(scores.sigmoid(), val_ref, chosen, penalty)
            deployed["teacher_nll"] = nll(val_teacher, chosen)
            entry = {"epoch": epoch, "train_objective_running": running / seen if seen else None,
                     "validation_objective": float(objective_loss(args.objective, scores, val_losses_for(args.reward, val_ref, val_teacher),
                                                                        penalty, None)),
                     "matched_validation": deployed, "logit_threshold": str(threshold)}
            curve.append(entry)
            if deployed[select_key] < best_nll - 1e-6:
                best_nll, best_epoch, stale = deployed[select_key], epoch, 0
                best_state = copy.deepcopy(router.state_dict())
            else:
                stale += 1
            (args.output_dir / f"{name}.curve.json").write_text(json.dumps(curve, indent=2))
            print(json.dumps({"penalty": penalty, "epoch": epoch, "train_objective": entry["train_objective_running"],
                              "validation_nll": deployed["token_nll"], "teacher_nll": deployed["teacher_nll"],
                              "best_epoch": best_epoch, "seconds": round(time.perf_counter() - start_time)}), flush=True)
            if stale >= args.patience:
                break
        router.load_state_dict(best_state)
        router.eval()
        scores = score_part(router, val, spec, args.block_rows, args.batch_size, args.device)
        threshold, chosen = calibrate_budget(scores, val_ref, target, penalty)
        bandit = metrics(scores.sigmoid(), val_ref, chosen, penalty)
        bandit["teacher_nll"] = nll(val_teacher, chosen)
        budget_curve = []
        for budget in budgets:
            bt, bm = calibrate_budget(scores, val_ref, budget, penalty)
            budget_curve.append({"target_continue_fraction": budget, "logit_threshold": str(bt),
                                 "bandit": point(val_ref, val_teacher, bm),
                                 "bandit_matched": point(val_ref, val_teacher, top_k(scores, budget)),
                                 **reference_points[budget]})
        report = {"penalty": penalty, "best_epoch": best_epoch, "epochs_run": len(curve) - 1,
                  "logit_threshold": str(threshold), "warm_start_check": warm,
                  "validation": {**baselines, "bandit": bandit}, "budget_curve": budget_curve,
                  "curve_file": f"{name}.curve.json",
                  "checkpoint_selection": f"lowest validation {select_name} at imitation's continuation budget",
                  "note": "Validation selects checkpoints and thresholds; local surrogate diagnostics on fixed "
                          "imitation histories, not unbiased test scores or answer accuracy."}
        checkpoint = {"schema": "router_v2", "router": args.router, "inputs": spec, "feature_dim": feature_dim,
                      "width": args.width, "depth": args.depth, "dropout": dropout or 0.0, "expansion": args.expansion,
                      "decider_init_args": getattr(router, "init_args", None), "init": args.init, "reward": args.reward, "objective": args.objective,
                      "state_dict": {k: v.cpu() for k, v in router.state_dict().items()},
                      "logit_threshold": threshold, "penalty": penalty,
                      "data_metadata": train.metadata, "report": report}
        torch.save(checkpoint, args.output_dir / f"{name}.pt")
        report_path.write_text(json.dumps(report, indent=2))
        results.append(report)
    best = min(results, key=lambda r: r["validation"]["bandit"][select_key])
    selected = torch.load(args.output_dir / f"lambda_{best['penalty']:g}.pt", map_location="cpu", weights_only=True)
    torch.save(selected, args.output_dir / "selected_router.pt")
    probe = build_router(args.router, feature_dim, spec, width=args.width, depth=args.depth,
                         dropout=args.dropout if args.dropout is not None else (None if args.router == "decider" else 0.0),
                         expansion=args.expansion, decider=decider)
    summary = {"status": "complete", "router": describe(probe), "inputs": spec, "reward": args.reward,
               "objective": args.objective,
               "init": args.init, "train_rows": n_train, "validation_rows": val.rows,
               "selected_penalty": best["penalty"], "selected_epoch": best["best_epoch"],
               "matched_validation": best["validation"], "sweep": results,
               "seconds": time.perf_counter() - start_time, "selection": f"validation matched-budget {select_name}"}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "sweep"}, indent=2), flush=True)


def val_losses_for(reward, reference, teacher):
    return reference if reward == "reference" else teacher


if __name__ == "__main__":
    main()
