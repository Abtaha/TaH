"""Score train_v2 routers on a packed held-out set (`pack_v2.py --split none`).

As `evaluate_test.py` (fixed validation thresholds, matched top-k budgets, per-problem
bootstrap; primary comparison: each training run's selected router against imitation,
matched at imitation's continuation rate), plus, from the v2 per-token values:

- teacher-expected NLL next to every reference-token NLL;
- two ceilings: the reference oracle (largest reference-token gain; uses the answer) and
  the teacher oracle (largest teacher-expected gain), both scored on the reference NLL;
- the baselines and ceilings over **every** reference token (not only the sampled rows).
"""
import argparse
import json
from pathlib import Path

import torch

from .data_v2 import Part
from .evaluate_test import paired, top_k
from .router_v2 import router_v2_from_checkpoint

SAME = ("backend", "model", "checkpoint_sha256", "imitation_threshold", "history_policy", "loss2", "hidden_size",
        "max_reference_tokens", "teacher")


def nll(losses, mask):
    return float(torch.where(mask, losses[:, 1], losses[:, 0]).mean())


def point(losses, teacher, mask):
    return {"continue_fraction": float(mask.float().mean()), "token_nll": nll(losses, mask),
            "teacher_nll": nll(teacher, mask)}


@torch.no_grad()
def scores_for(router, part, spec, block_rows, batch_size):
    out = []
    for start, end in part.blocks(block_rows):
        out += [router(x).float() for x in part.inputs(spec, start, end).split(batch_size)]
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="pack_v2 output with part 'all'")
    p.add_argument("--training-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budgets", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--block-rows", type=int, default=16384)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(args.threads)
    part = Part(args.data, "all")
    ref, teacher = part.losses("reference"), part.losses("teacher")
    imitation = part.row_field("imitation_depth") == 2
    entropy = part.scalar("entropy_1")
    row_problem = part.row_field("problem").long()
    target = float(imitation.float().mean())
    budgets = sorted(set(args.budgets) | {target})
    oracle_ref, oracle_teacher = ref[:, 0] - ref[:, 1], teacher[:, 0] - teacher[:, 1]
    held_out = {q["id"] for q in part.problems}

    routers = {}
    for directory in args.training_dirs:
        config = json.loads((directory / "config.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        overlap = held_out & set(config["train_problem_ids"] + config["validation_problem_ids"])
        if overlap:
            raise ValueError(f"{directory}: {len(overlap)} held-out problems were used in training")
        batch_size = config["training"]["batch_size"]
        for report in summary["sweep"]:
            checkpoint = torch.load(directory / f"lambda_{report['penalty']:g}.pt", map_location="cpu", weights_only=True)
            differ = [k for k in SAME if checkpoint["data_metadata"].get(k) != part.metadata.get(k)]
            # The teacher settings hash covers the problem list, which differs by design between
            # training and held-out sets: compare the teacher model and its top-k instead.
            if "teacher" in differ and all(checkpoint["data_metadata"]["teacher"][k] == part.metadata["teacher"][k]
                                           for k in ("model", "top_k")):
                differ.remove("teacher")
            if differ:
                raise ValueError(f"{directory}: held-out data differs from the training data in {differ}")
            part.check_spec(checkpoint["inputs"])
            router = router_v2_from_checkpoint(checkpoint)
            name = f"{directory.name}/lambda_{report['penalty']:g}"
            routers[name] = dict(scores=scores_for(router, part, checkpoint["inputs"], args.block_rows, batch_size),
                                 threshold=checkpoint["logit_threshold"], report=report, directory=directory.name,
                                 selected=report["penalty"] == summary["selected_penalty"])

    result = {"data": str(args.data), "problems": len(part.problems), "rows": part.rows, "tokens": part.tokens,
              "imitation_continue_fraction": target,
              "primary": "each training run's selected router vs imitation, matched at imitation's continuation rate",
              "baselines": {"always_1": point(ref, teacher, torch.zeros_like(imitation)),
                            "always_2": point(ref, teacher, torch.ones_like(imitation)),
                            "imitation": point(ref, teacher, imitation),
                            "oracle_reference_unconstrained": point(ref, teacher, oracle_ref > 0),
                            "oracle_teacher_unconstrained": point(ref, teacher, oracle_teacher > 0)},
              "fixed_thresholds": {name: point(ref, teacher, r["scores"] > r["threshold"]) for name, r in routers.items()},
              "matched": {}, "comparisons": {}}
    for budget in budgets:
        label = "imitation_budget" if budget == target else f"{budget:g}"
        entry = {"budget": budget,
                 "oracle_reference": point(ref, teacher, top_k(oracle_ref, budget)),
                 "oracle_teacher": point(ref, teacher, top_k(oracle_teacher, budget)),
                 "entropy": point(ref, teacher, top_k(entropy, budget))}
        for name, r in routers.items():
            entry[name] = point(ref, teacher, top_k(r["scores"], budget))
        result["matched"][label] = entry

    # Every reference token (no hidden states needed for these).
    t_ref, t_teacher = part.losses("reference", tokens=True), part.losses("teacher", tokens=True)
    t_imitation = part.token_field("imitation_depth") == 2
    t_entropy = part.scalar("entropy_1", tokens=True)
    t_target = float(t_imitation.float().mean())
    result["all_tokens"] = {"imitation_continue_fraction": t_target, "imitation": point(t_ref, t_teacher, t_imitation),
                            "always_1": point(t_ref, t_teacher, torch.zeros_like(t_imitation))}
    for budget in sorted(set(args.budgets) | {t_target}):
        label = "imitation_budget" if budget == t_target else f"{budget:g}"
        result["all_tokens"][label] = {
            "oracle_reference": point(t_ref, t_teacher, top_k(t_ref[:, 0] - t_ref[:, 1], budget)),
            "oracle_teacher": point(t_ref, t_teacher, top_k(t_teacher[:, 0] - t_teacher[:, 1], budget)),
            "entropy": point(t_ref, t_teacher, top_k(t_entropy, budget))}

    compare = lambda base, cand: paired(ref, base, cand, row_problem, args.bootstrap, args.seed)  # noqa: E731
    for name, r in routers.items():
        role = "primary" if r["selected"] else "secondary"
        result["comparisons"][f"{role}:{name}_vs_imitation_matched"] = compare(imitation, top_k(r["scores"], target))
        if r["selected"]:
            result["comparisons"][f"{name}_vs_imitation_fixed_threshold"] = compare(imitation, r["scores"] > r["threshold"])
            result["comparisons"][f"{name}_vs_entropy_matched"] = compare(top_k(entropy, target), top_k(r["scores"], target))
    result["comparisons"]["oracle_reference_vs_imitation_matched"] = compare(imitation, top_k(oracle_ref, target))
    result["comparisons"]["oracle_teacher_vs_imitation_matched"] = compare(imitation, top_k(oracle_teacher, target))
    result["note"] = ("Local next-token NLL on fixed imitation histories (teacher forcing), not answer accuracy. "
                      "Both oracles use information unavailable at inference (the reference token, the teacher).")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("problems", "rows", "imitation_continue_fraction", "baselines",
                                              "comparisons")}, indent=2))


if __name__ == "__main__":
    main()
