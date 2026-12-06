"""pack_v2, data_v2, train_v2, evaluate_v2 and the decider-shaped router on tiny CPU data."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from . import engine_run, evaluate_v2, pack_v2, train_v2
from .data_v2 import DECIDER_LAYERS, Part, input_spec
from .router_v2 import DeciderRouter, router_v2_from_checkpoint
from .test_collection_v2 import LAYERS, write_teacher
from .test_scaleout import collect_args, load, setup  # noqa: F401  (pytest fixture)

MODEL = Path(__file__).resolve().parents[2] / 'models' / 'TaH-plus-0.6B'


def collect(model_dir, refs, tmp_path, name):
    teacher_dir, out = tmp_path / f'{name}_teacher', tmp_path / name
    write_teacher(teacher_dir, refs)
    engine_run.collect(collect_args(model_dir, refs, out, batch_size=2, teacher_dir=teacher_dir,
                                    feature_layers=list(LAYERS), keep_mode='uniform', keep_rate=0.6,
                                    validation_keep_rate=0.6))
    return out


def pack(monkeypatch, run, refs, out, *options):
    monkeypatch.setattr(sys, 'argv', ['pack_v2', '--run-dir', str(run), '--references', str(refs),
                                      '--output-dir', str(out), *options])
    pack_v2.main()
    return out


def test_pack_keeps_every_value(setup, tmp_path, monkeypatch):
    model_dir, refs = setup
    run = collect(model_dir, refs, tmp_path, 'run')
    packed = pack(monkeypatch, run, refs, tmp_path / 'packed', '--bucket-mb', '0.002')
    again = pack(monkeypatch, run, refs, tmp_path / 'packed2', '--bucket-mb', '0.002')
    assert json.loads((packed / 'packed.json').read_text())['parts']['train']['buckets'] > 1
    for path in packed.rglob('*.bin'):
        assert path.read_bytes() == (again / path.relative_to(packed)).read_bytes(), path  # deterministic
    records = engine_run.load_references(refs)
    seen = set()
    for name in ('train', 'validation'):
        part = Part(packed, name)
        problem = part.row_field('problem')
        index = part.row_field('reference_index')
        token_offset = 0
        for number, info in enumerate(part.problems):
            shard = load(engine_run.shard_path(run, info['id']))
            seen.add(info['id'])
            rows = (problem == number).nonzero().squeeze(1)
            order = rows[index[rows].argsort()]
            assert index[order].tolist() == [r['reference_index'] for r in shard['rows']]
            hidden = shard['metadata']['hidden_size']
            for k, layer in enumerate(LAYERS):
                assert torch.equal(part.row_field(f'layer_{layer}')[order], shard['features'][:, k * hidden:(k + 1) * hidden])
            assert torch.equal(part.row_field('tail')[order], shard['features'][:, -2:])
            kept = index[order].long()
            assert torch.equal(part.row_field('topk_logits')[order], shard['token_topk_logits'][kept])
            assert torch.equal(part.row_field('scalars')[order], shard['token_scalars'][kept])
            assert torch.equal(part.row_field('action_losses')[order], shard['action_losses'])
            n = info['reference_tokens']
            span = slice(token_offset, token_offset + n)
            assert torch.equal(part.token_field('action_losses')[span], shard['problem']['all_action_losses'])
            assert torch.equal(part.token_field('scalars')[span], shard['token_scalars'])
            token_offset += n
        assert token_offset == part.tokens
    assert seen == {r['id'] for r in records}
    # Inputs: layers, then logits and decision-time scalars; post-decision values are refused.
    part = Part(packed, 'train')
    spec = input_spec('all', layers=list(LAYERS))
    x = part.inputs(spec)
    assert x.shape[1] == len(LAYERS) * 32 + 97 + 8
    with pytest.raises(ValueError, match='before the second pass'):
        input_spec(scalars=['teacher_loss_1'])
    held = pack(monkeypatch, run, refs, tmp_path / 'held', '--split', 'none')
    assert Part(held, 'all').rows == sum(Part(packed, n).rows for n in ('train', 'validation'))


def test_train_and_evaluate_v2(setup, tmp_path, monkeypatch):
    model_dir, refs = setup
    packed = pack(monkeypatch, collect(model_dir, refs, tmp_path, 'run'), refs, tmp_path / 'packed')
    out = tmp_path / 'train'
    argv = ['train_v2', '--data', str(packed), '--output-dir', str(out), '--inputs', 'all', '--layers', *map(str, LAYERS),
            '--reward', 'teacher', '--penalties', '0', '0.1', '--epochs', '2', '--block-rows', '4', '--batch-size', '3',
            '--threads', '1', '--depth', '2', '--width', '8']
    monkeypatch.setattr(sys, 'argv', argv)
    train_v2.main()
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['status'] == 'complete' and summary['reward'] == 'teacher'
    report = summary['sweep'][0]
    assert {'oracle_reference', 'oracle_teacher', 'entropy', 'bandit'} <= set(report['budget_curve'][0])
    # The checkpoint reproduces the reported validation decisions.
    checkpoint = torch.load(out / 'lambda_0.pt', weights_only=True)
    router = router_v2_from_checkpoint(checkpoint)
    val = Part(packed, 'validation')
    scores = train_v2.score_part(router, val, checkpoint['inputs'], 4, 3, 'cpu')
    chosen = scores > checkpoint['logit_threshold']
    assert abs(train_v2.nll(val.losses('reference'), chosen) - checkpoint['report']['validation']['bandit']['token_nll']) < 1e-6
    # Rerun resumes from the saved reports.
    train_v2.main()
    # Held-out evaluation: a different problem set; the training set itself is refused.
    other = tmp_path / 'other.jsonl'
    other.write_text('\n'.join(json.dumps(dict(id=f'h{i}', question='h' * (i + 2), reference='s' * (i + 2)))
                               for i in range(4)))
    held = pack(monkeypatch, collect(model_dir, other, tmp_path, 'held_run'), other, tmp_path / 'held', '--split', 'none')
    monkeypatch.setattr(sys, 'argv', ['evaluate_v2', '--data', str(held), '--training-dirs', str(out),
                                      '--output', str(tmp_path / 'eval.json'), '--bootstrap', '50', '--threads', '1'])
    evaluate_v2.main()
    result = json.loads((tmp_path / 'eval.json').read_text())
    assert any(k.startswith('primary:') for k in result['comparisons'])
    assert 'oracle_teacher' in result['all_tokens']['imitation_budget']
    same = pack(monkeypatch, collect(model_dir, refs, tmp_path, 'same_run'), refs, tmp_path / 'same', '--split', 'none')
    monkeypatch.setattr(sys, 'argv', ['evaluate_v2', '--data', str(same), '--training-dirs', str(out),
                                      '--output', str(tmp_path / 'bad.json'), '--threads', '1'])
    with pytest.raises(ValueError, match='used in training'):
        evaluate_v2.main()


@pytest.mark.skipif(not (MODEL / 'iter_decider.bin').exists(), reason='needs the TaH-plus-0.6B checkpoint')
def test_decider_router_reproduces_the_checkpoint_decider():
    from tah.engine.decider import MLPIterDecider
    payload = torch.load(MODEL / 'iter_decider.bin', weights_only=True)
    reference = MLPIterDecider(**payload['init_args'], dtype=torch.float32).eval()
    reference.load_state_dict({k: v.float() for k, v in payload['state_dict'].items()})
    router = DeciderRouter(payload['init_args']).eval()
    router.load_decider(payload)
    torch.manual_seed(0)
    hidden = torch.randn(16, 29, 1024)
    logits = torch.randn(16, 500) * 5
    _, raw, _ = reference(logits, 1, hidden)
    x = torch.cat((hidden[:, list(DECIDER_LAYERS)].flatten(1), logits.topk(100, dim=-1).values), 1)
    with torch.no_grad():
        assert torch.allclose(router(x), raw, atol=1e-5, rtol=1e-5)
    assert np.isclose(sum(p.numel() for p in router.parameters()) / 1e6, 4.8, atol=0.2)


def test_logistic_objective_does_not_saturate():
    losses = torch.tensor([[1.0, 0.2], [0.5, 2.0]])  # continuing helps the first token, hurts the second
    logits = torch.tensor([-30.0, -30.0], requires_grad=True)  # saturated "never continue"
    train_v2.objective_loss('bandit', logits, losses, 0.0, None).backward()
    assert logits.grad.abs().max() < 1e-10  # the bandit objective has stopped learning
    logits.grad = None
    train_v2.objective_loss('logistic', logits, losses, 0.0, None).backward()
    assert logits.grad[0] < -0.1 and abs(float(logits.grad[1])) < 1e-10  # still pushes the helpful token up
