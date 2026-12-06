"""Deeper routers (train_sweep --depth/--dropout): defaults keep the original router and config."""
import json
import sys

import pytest
import torch

from . import train_sweep
from .core import BanditRouter, router_from_checkpoint
from .test_evaluate_test import make_cache


def test_depth_one_is_the_original_router():
    router = BanditRouter(10, 16)
    assert list(router.state_dict()) == ["mean", "scale", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias"]
    with pytest.raises(ValueError):
        BanditRouter(10, 16, dropout=0.1)


def test_deep_router_round_trips_through_a_checkpoint():
    torch.manual_seed(0)
    router = BanditRouter(10, 16, depth=4, dropout=0.1).eval()
    checkpoint = dict(state_dict=router.state_dict(), feature_dim=10, width=16, depth=4, dropout=0.1)
    x = torch.randn(5, 10)
    assert torch.equal(router(x), router_from_checkpoint(checkpoint)(x))
    old = dict(state_dict=BanditRouter(10, 16).state_dict(), feature_dim=10, width=16)
    assert router_from_checkpoint(old)(x).shape == (5,)


def sweep(monkeypatch, tmp_path, name, *options):
    out = tmp_path / name
    monkeypatch.setattr(sys, "argv", ["train_sweep", "--cache", str(tmp_path / "cache.pt"), "--output-dir", str(out),
                                      "--penalties", "0", "--epochs", "2", "--batch-size", "16", "--threads", "1",
                                      *options])
    train_sweep.main()
    return json.loads((out / "config.json").read_text())["training"], torch.load(out / "lambda_0.pt", weights_only=True)


def test_train_sweep_depth_option(monkeypatch, tmp_path):
    make_cache(tmp_path / "cache.pt", [f"p{i}" for i in range(10)], seed=0)
    default, checkpoint = sweep(monkeypatch, tmp_path, "default")
    assert "depth" not in default and "dropout" not in default and checkpoint["depth"] == 1
    deep, checkpoint = sweep(monkeypatch, tmp_path, "deep", "--depth", "3", "--dropout", "0.1")
    assert deep["depth"] == 3 and deep["dropout"] == 0.1
    assert router_from_checkpoint(checkpoint).net.blocks.__len__() == 2
    wide, checkpoint = sweep(monkeypatch, tmp_path, "wide", "--depth", "3", "--expansion", "4")
    assert wide["expansion"] == 4 and "dropout" not in wide
    assert router_from_checkpoint(checkpoint).net.blocks[0][1].out_features == 64 * 4
