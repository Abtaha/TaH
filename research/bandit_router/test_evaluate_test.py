"""evaluate_test.py on a synthetic cache and training directory (CPU only)."""
import json
import sys

import pytest
import torch

from . import evaluate_test
from .core import BanditRouter, rows_to_columns

DIM = 8
METADATA = dict(backend="tah_engine", model="m", checkpoint_sha256={"a": "1"}, imitation_threshold=0.9,
                history_policy="frozen_imitation", loss2="native_additive_logits", hidden_layers=[0, 1, 2],
                hidden_size=2, feature_order="shallow,middle,final,entropy,max_probability")


def make_cache(path, ids, seed, **metadata):
    generator = torch.Generator().manual_seed(seed)
    problems, parts, start = [], [], 0
    for number, pid in enumerate(ids):
        n = 20 + number
        parts.append(rows_to_columns([dict(reference_index=i, position=i, input_id=1, target_id=2,
                                           imitation_depth=2 if i % 7 == 0 else 1, history_sha256="00" * 32)
                                      for i in range(n)], number))
        problems.append(dict(id=pid, question=f"question {pid}", row_start=start, row_end=start + n))
        start += n
    columns = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    cache = dict(schema_version=4, features=torch.randn(start, DIM, generator=generator).half(),
                 action_losses=torch.rand(start, 2, generator=generator) * 2, weights=torch.ones(start),
                 row_columns=columns, problems=problems, metadata={**METADATA, **metadata})
    torch.save(cache, path)
    return cache


def make_training(root, cache, train_ids, validation_ids):
    """Two routers whose saved reports are computed exactly as train_sweep does."""
    root.mkdir()
    (root / "config.json").write_text(json.dumps(dict(training=dict(threads=1, batch_size=16),
                                                      train_problem_ids=train_ids,
                                                      validation_problem_ids=validation_ids)))
    rows = torch.cat([torch.arange(p["row_start"], p["row_end"]) for p in cache["problems"]
                      if p["id"] in validation_ids])
    states, losses = cache["features"][rows], cache["action_losses"][rows]
    sweep = []
    for penalty in (0.0, 0.1):
        torch.manual_seed(int(penalty * 10))
        router = BanditRouter(DIM).eval()
        with torch.no_grad():
            scores = torch.cat([router(x) for x in states.split(16)])
        threshold = float(scores.sort(descending=True).values[len(scores) // 7])
        entropy_threshold = float(states[:, -2].float().median())
        chosen = scores > threshold
        report = dict(penalty=penalty, logit_threshold=str(threshold), entropy_threshold=str(entropy_threshold),
                      budget_curve=[dict(target_continue_fraction=0.5, logit_threshold=str(float(scores.median())),
                                         entropy_threshold=str(entropy_threshold))],
                      validation=dict(bandit=evaluate_test.summary(losses, chosen)))
        torch.save(dict(state_dict=router.state_dict(), feature_dim=DIM, width=64, logit_threshold=threshold,
                        penalty=penalty, cache_metadata=cache["metadata"], report=report),
                   root / f"lambda_{penalty:g}.pt")
        sweep.append(report)
    (root / "summary.json").write_text(json.dumps(dict(selected_penalty=0.1, sweep=sweep)))


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["evaluate_test", *map(str, argv)])
    evaluate_test.main()


@pytest.fixture
def setup(tmp_path):
    train_ids, validation_ids = [f"t{i}" for i in range(6)], ["v0", "v1", "v2"]
    training_cache = make_cache(tmp_path / "train.pt", train_ids + validation_ids, seed=0)
    make_training(tmp_path / "training", training_cache, train_ids, validation_ids)
    return tmp_path


def test_validation_split_reproduces_saved_reports(monkeypatch, setup):
    out = setup / "validation.json"
    run(monkeypatch, "--cache", setup / "train.pt", "--training-dir", setup / "training", "--output", out,
        "--split", "validation", "--bootstrap", 200)
    result = json.loads(out.read_text())
    assert result["reproduced_saved_reports"] is True and result["problems"] == 3


def test_validation_split_rejects_a_report_that_does_not_match(monkeypatch, setup):
    checkpoint = torch.load(setup / "training/lambda_0.pt", weights_only=True)
    checkpoint["logit_threshold"] -= 0.5
    torch.save(checkpoint, setup / "training/lambda_0.pt")
    with pytest.raises(AssertionError, match="does not reproduce"):
        run(monkeypatch, "--cache", setup / "train.pt", "--training-dir", setup / "training",
            "--output", setup / "v.json", "--split", "validation", "--bootstrap", 200)


def test_held_out_cache_matched_budgets_and_oracle_bound(monkeypatch, setup):
    make_cache(setup / "test.pt", ["x0", "x1", "x2", "x3"], seed=1)
    out = setup / "test.json"
    run(monkeypatch, "--cache", setup / "test.pt", "--training-dir", setup / "training", "--output", out,
        "--bootstrap", 200)
    result = json.loads(out.read_text())
    rows = result["rows"]
    for point in result["matched"].values():
        k = round(point["budget"] * rows)
        for name, value in point.items():
            if name != "budget":
                assert value["continue_fraction"] == pytest.approx(k / rows)
                assert point["oracle"]["token_nll"] <= value["token_nll"] + 1e-7
    assert result["baselines"]["oracle_unconstrained"]["token_nll"] <= result["matched"]["imitation_budget"]["oracle"]["token_nll"] + 1e-7
    primary = result["comparisons"]["primary_selected_vs_imitation_matched"]
    low, high = primary["problem_bootstrap_nll_gain_95_interval"]
    assert low <= high and primary["problems_improved"] + primary["problems_worsened"] + primary["problems_tied"] == 4


def test_held_out_cache_must_not_contain_training_problems(monkeypatch, setup):
    make_cache(setup / "test.pt", ["x0", "t1"], seed=1)
    with pytest.raises(ValueError, match="used in training"):
        run(monkeypatch, "--cache", setup / "test.pt", "--training-dir", setup / "training",
            "--output", setup / "t.json")


def test_held_out_cache_must_match_feature_settings(monkeypatch, setup):
    make_cache(setup / "test.pt", ["x0", "x1"], seed=1, hidden_layers=[0, 1, 3])
    with pytest.raises(ValueError, match="hidden_layers"):
        run(monkeypatch, "--cache", setup / "test.pt", "--training-dir", setup / "training",
            "--output", setup / "t.json")
