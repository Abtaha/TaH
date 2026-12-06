"""Collection v2 (engine_batch_v2) on the tiny CPU model: v1 values unchanged, extras correct, end to end."""
import json
from types import SimpleNamespace

import pytest
import torch

from . import engine_run
from .engine_batch import BatchedEnginePairs
from .engine_batch_v2 import SCALARS, BatchedEnginePairsV2
from .test_batching import PROBLEMS, tiny_model
from .test_scaleout import Tokenizer, collect_args, load, setup  # noqa: F401  (pytest fixture)

LAYERS = (0, 1, 2)  # tiny model: 2 transformer layers; 0 is the embedding output


def run(pairs, teachers=None):
    """Each problem alone in lane 0 (others idle); {name: (depths, features, losses, extras)}."""
    results = {}
    for name, (prompt, ref) in PROBLEMS.items():
        kwargs = {} if teachers is None else dict(teacher=teachers[name])
        prefill = pairs.start(0, name, prompt, len(prompt) + len(ref), **kwargs)
        tokens, depths = prompt + ref, []
        for p in range(len(prompt) - 1, len(tokens) - 1):
            depths.append(pairs.step([(tokens[p], tokens[p + 1], p)] + [None] * (pairs.batch_size - 1))[0])
        extra = pairs.finish_extra(0) if teachers is not None else None
        features, losses = pairs.finish(0)
        results[name] = (prefill + depths, features, losses, extra)
    return results


def one_hot_teacher(k=4):
    """Teacher putting all mass on the reference token: its expected losses are the reference losses."""
    teachers = {}
    for name, (_, ref) in PROBLEMS.items():
        ids = torch.tensor(ref)[:, None].repeat(1, k)
        ids[:, 1:] = (ids[:, 1:] + torch.arange(1, k)) % 97
        probs = torch.zeros(len(ref), k)
        probs[:, 0] = 1
        teachers[name] = (ids, probs)
    return teachers


def test_v2_keeps_v1_values_and_extras_are_consistent(tmp_path):
    model = tiny_model(tmp_path, 0.5)
    v1 = run(BatchedEnginePairs(model, 3, 8))
    v2 = run(BatchedEnginePairsV2(model, 3, 8, layers=LAYERS, teacher_topk=4), one_hot_teacher())
    hidden = model.config['hidden_size']
    for name in PROBLEMS:
        depths1, features1, losses1, _ = v1[name]
        depths2, features2, losses2, extra = v2[name]
        assert depths1 == depths2 and torch.equal(losses1, losses2)
        # v1 layers (1, 1, 2) are columns of v2's (0, 1, 2); the entropy/max-probability tail is shared.
        layer = lambda f, i: f[:, i * hidden:(i + 1) * hidden]  # noqa: E731
        assert torch.equal(layer(features1, 0), layer(features2, 1)) and torch.equal(layer(features1, 2), layer(features2, 2))
        assert torch.equal(features1[:, -2:], features2[:, -2:])
        s = extra['token_scalars']
        assert s.shape == (len(PROBLEMS[name][1]), len(SCALARS)) and torch.isfinite(s).all()
        col = {n: s[:, i] for i, n in enumerate(SCALARS)}
        assert torch.equal(col['entropy_1'], features2[:, -2].float().to(s.dtype)) or \
            torch.allclose(col['entropy_1'], features2[:, -2].float(), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(col['teacher_loss_1'], losses2[:, 0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(col['teacher_loss_2'], losses2[:, 1], rtol=1e-5, atol=1e-5)
        assert torch.all(col['teacher_topk_mass'] == 1)
        assert torch.all((col['decider_probability'] > 0.5) == (torch.tensor(depths2[-len(s):]) == 2))
        assert torch.all(col['kl_2_from_1'] >= -1e-6) and torch.all(col['kl_1_from_2'] >= -1e-6)
        assert torch.all(col['top1_prob_1'] >= col['top2_prob_1'])
        assert extra['token_topk_logits'].shape == (len(s), min(100, model.config['vocab_size']))


def test_v2_lane_independence(tmp_path):
    model = tiny_model(tmp_path, 0.5)
    teachers = one_hot_teacher()
    alone = run(BatchedEnginePairsV2(model, 3, 8, layers=LAYERS, teacher_topk=4), teachers)
    pairs = BatchedEnginePairsV2(model, 3, 8, layers=LAYERS, teacher_topk=4)
    names = list(PROBLEMS)
    # x in lane 0 while lanes 1 and 2 run other problems.
    started = {}
    for lane, name in enumerate(names[:3]):
        prompt, ref = PROBLEMS[name]
        pairs.start(lane, name, prompt, len(prompt) + len(ref), teacher=teachers[name])
        started[lane] = (name, prompt + ref, len(prompt) - 1, 0)
    results = {}
    while started:
        inputs = []
        for lane in range(3):
            if lane not in started:
                inputs.append(None)
                continue
            _, tokens, first, done = started[lane]
            p = first + done
            inputs.append((tokens[p], tokens[p + 1], p))
        pairs.step(inputs)
        for lane in list(started):
            name, tokens, first, done = started[lane]
            done += 1
            started[lane] = (name, tokens, first, done)
            if first + done == len(tokens) - 1:
                extra = pairs.finish_extra(lane)
                results[name] = (pairs.finish(lane), extra)
                del started[lane]
    for name, ((features, losses), extra) in results.items():
        assert torch.equal(features, alone[name][1]) and torch.equal(losses, alone[name][2])
        assert torch.equal(extra['token_scalars'], alone[name][3]['token_scalars'])
        assert torch.equal(extra['token_topk_logits'], alone[name][3]['token_topk_logits'])


def write_teacher(teacher_dir, refs, k=4):
    (teacher_dir / 'problems').mkdir(parents=True)
    (teacher_dir / 'teacher.json').write_text(json.dumps(dict(teacher='tiny', top_k=k)))
    generator = torch.Generator().manual_seed(0)
    for record in engine_run.load_references(refs):
        _, ref = engine_run.encode_problem(Tokenizer(), record, 8, 64)
        probs = torch.rand(len(ref), k, generator=generator)
        torch.save(dict(problem_id=record['id'], reference_tokens=len(ref),
                        top_ids=torch.randint(97, (len(ref), k), generator=generator).int(),
                        top_probs=(probs / probs.sum(-1, keepdim=True) * 0.9).half()),
                   teacher_dir / 'problems' / f"{record['id']}.pt")


def test_collect_v2_end_to_end_and_verify(setup, tmp_path):
    model_dir, refs = setup
    teacher_dir, out = tmp_path / 'teacher', tmp_path / 'v2'
    write_teacher(teacher_dir, refs)
    args = collect_args(model_dir, refs, out, batch_size=2, teacher_dir=teacher_dir, feature_layers=list(LAYERS),
                        keep_mode='uniform', keep_rate=0.5, validation_keep_rate=0.5)
    engine_run.collect(args)
    settings = json.loads((out / 'collection.json').read_text())
    assert settings['feature_layers'] == list(LAYERS) and settings['token_scalars'] == list(SCALARS)
    assert settings['teacher']['top_k'] == 4 and not (out / 'cache.pt').exists()
    records = engine_run.load_references(refs)
    for record in records:
        shard = load(engine_run.shard_path(out, record['id']))
        n = len(shard['problem']['reference_token_ids'])
        assert shard['token_scalars'].shape == (n, len(SCALARS)) and shard['token_topk_logits'].shape[0] == n
        assert shard['features'].shape[1] == len(LAYERS) * 32 + 2
        assert shard['metadata']['hidden_layers'] == list(LAYERS)
    verify = SimpleNamespace(model=str(model_dir), device='cpu', run_dir=out, references=refs, cache=None,
                             shard='0/1', max_problems=None, teacher_dir=teacher_dir)
    engine_run.verify(verify)
    report = json.loads((out / 'verification.json').read_text())
    assert report['token_extras'] == 'bit_exact' and report['verified_problems'] == len(records)
    # A changed extra is detected.
    path = engine_run.shard_path(out, records[0]['id'])
    shard = load(path)
    shard['token_scalars'][0, 0] += 1
    torch.save(shard, path)
    with pytest.raises(AssertionError, match='token scalars differ'):
        engine_run.verify(verify)
    # A v2 option without a teacher is refused.
    with pytest.raises(ValueError, match='needs --teacher-dir'):
        engine_run.collect(collect_args(model_dir, refs, tmp_path / 'bad', batch_size=2, feature_layers=[0, 1]))
