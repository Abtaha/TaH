"""Compare VM2's cross-machine check with the same 3 problems collected on KAIST.

Different GPUs do not give bit-identical numbers. Rows are compared up to the first
position where the two imitation histories differ (after that the contexts differ).
Usage (on KAIST): python -m research.bandit_router.vm2.crosscheck_compare VM2_CACHE KAIST_CACHE
"""
import json
import sys

import torch

from research.bandit_router.core import row_dicts

vm2 = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
kaist = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
by_id = {p["id"]: p for p in kaist["problems"]}
report = []
for p in vm2["problems"]:
    k = by_id[p["id"]]
    a, b = p["imitation_history_depths"], k["imitation_history_depths"]
    first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    prompt = len(p["prompt_token_ids"]) - 1
    n = (len(p["reference_token_ids"]) if first_diff is None else max(0, first_diff - prompt))
    fa = vm2["features"][p["row_start"]:p["row_start"] + n].float()
    fb = kaist["features"][k["row_start"]:k["row_start"] + n].float()
    la = vm2["action_losses"][p["row_start"]:p["row_start"] + n]
    lb = kaist["action_losses"][k["row_start"]:k["row_start"] + n]
    report.append({
        "problem": p["id"], "tokens": len(p["reference_token_ids"]),
        "histories_identical": first_diff is None, "first_history_difference": first_diff,
        "rows_compared": n,
        "feature_relative_rms_difference": float(((fa - fb) ** 2).sum().sqrt() / (fb ** 2).sum().sqrt()) if n else None,
        "loss_stop_max_abs_difference": float((la[:, 0] - lb[:, 0]).abs().max()) if n else None,
        "loss_continue_max_abs_difference": float((la[:, 1] - lb[:, 1]).abs().max()) if n else None,
        "loss_mean_abs_difference": float((la - lb).abs().mean()) if n else None,
    })
print(json.dumps({"vm2_device": vm2.get("collected_on"), "kaist_device": kaist.get("collected_on"),
                  "problems": report}, indent=2))
