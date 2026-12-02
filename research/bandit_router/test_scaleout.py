"""Sharded collection, merge, token sampling, replay and low-memory training."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from tah.engine.model import EagerTaHModel
from tah.engine.tests.test_model import reference
from . import engine_run, train_sweep
from .core import bandit_loss, digest, row_dicts, row_table
from .engine import EnginePairs


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [3, 7, 11 + 2 * (len(messages[0]['content']) % 2)]

    def encode(self, text, **kwargs):
        return [13, 17, 19, 13, 17, 19][:3 + len(text) % 4]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    reference(model_dir, max_iter=2, label=False)

    def load(args):
        model = EagerTaHModel.from_pretrained(args.model).eval()
        (model.eval_iter_decider or model.iter_decider).threshold.data.fill_(args.imitation_threshold)
        return model, Tokenizer()

    monkeypatch.setattr(engine_run, 'load_engine_model', load)
    refs = tmp_path / 'references.jsonl'
    refs.write_text('\n'.join(json.dumps(dict(id=f'p{i}', question='q' * (i + 1), reference='r' * (i + 1)))
                              for i in range(6)))
    return model_dir, refs


def collect_args(model_dir, refs, out, **overrides):
    args = dict(model=str(model_dir), device='cpu', references=refs, output_dir=out, seed=42,
                imitation_threshold=.5, max_reference_tokens=8, shard='0/1', keep_mode='all', keep_rate=1.0,
                smart_gap_cutoff=None, validation_fraction=0.1, validation_keep_rate=1.0)
    args.update(overrides)
    return SimpleNamespace(**args)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def test_collector_matches_per_token_step(setup, tmp_path):
    model_dir, refs = setup
    out = tmp_path / 'run'
    engine_run.collect(collect_args(model_dir, refs, out))
    cache = load(out / 'cache.pt')
    model, _ = engine_run.load_engine_model(SimpleNamespace(model=str(model_dir), device='cpu', imitation_threshold=.5))
    pairs = EnginePairs(model, 64)
    depths_seen = set()
    for problem in cache['problems']:
        prompt, ref = problem['prompt_token_ids'], problem['reference_token_ids']
        history = pairs.start(prompt, len(prompt) + len(ref))
        prefix, current = prompt[:-1].copy(), prompt[-1]
        for index, target in enumerate(ref):
            state, loss, depth = pairs.step(current, target, len(prefix))
            row = problem['row_start'] + index
            assert torch.equal(cache['features'][row], state.half())
            assert torch.equal(cache['action_losses'][row], loss)
            assert torch.equal(problem['all_action_losses'][index], loss)
            saved = row_dicts(cache)[row]
            assert saved['history_sha256'] == digest(dict(tokens=prefix, depths=history))
            assert (saved['imitation_depth'], saved['position'], saved['input_id'], saved['target_id']) == \
                (depth, len(prefix), current, target)
            depths_seen.add(depth)
            prefix.append(current)
            history.append(depth)
            current = target
        assert history == problem['imitation_history_depths']
        pairs.release()
    assert torch.all(cache['weights'] == 1)


def test_shards_merge_equals_single_worker(setup, tmp_path):
    model_dir, refs = setup
    single, sharded = tmp_path / 'single', tmp_path / 'sharded'
    engine_run.collect(collect_args(model_dir, refs, single))
    for k in (1, 0, 2):
        engine_run.collect(collect_args(model_dir, refs, sharded, shard=f'{k}/3'))
    assert not (sharded / 'cache.pt').exists()
    assert sorted(p.name for p in sharded.glob('progress.shard*')) == [f'progress.shard{k}of3.json' for k in range(3)]
    engine_run.merge(SimpleNamespace(references=refs, output_dir=sharded))
    a, b = load(single / 'cache.pt'), load(sharded / 'cache.pt')
    for key in ('features', 'action_losses', 'weights'):
        assert torch.equal(a[key], b[key])
    assert row_dicts(a) == row_dicts(b) and a['metadata'] == b['metadata']
    assert [(p['id'], p['row_start'], p['row_end']) for p in a['problems']] == \
        [(p['id'], p['row_start'], p['row_end']) for p in b['problems']]
    # Resuming a finished shard is a no-op.
    engine_run.collect(collect_args(model_dir, refs, sharded, shard='1/3'))


def test_merge_refuses_missing_shards(setup, tmp_path):
    model_dir, refs = setup
    out = tmp_path / 'partial'
    engine_run.collect(collect_args(model_dir, refs, out, shard='0/2'))
    with pytest.raises(ValueError, match='not collected yet'):
        engine_run.merge(SimpleNamespace(references=refs, output_dir=out))


@pytest.mark.parametrize('mode,extra', [('uniform', {}), ('smart', {'smart_gap_cutoff': 0.5})])
def test_sampling_keeps_validation_and_weights(setup, tmp_path, mode, extra):
    model_dir, refs = setup
    full_dir, out = tmp_path / 'full', tmp_path / mode
    engine_run.collect(collect_args(model_dir, refs, full_dir))
    options = dict(keep_mode=mode, keep_rate=0.5, validation_fraction=0.34, **extra)
    engine_run.collect(collect_args(model_dir, refs, out, **options))
    full, cache = load(full_dir / 'cache.pt'), load(out / 'cache.pt')
    settings = json.loads((out / 'collection.json').read_text())
    records = engine_run.load_references(refs)
    validation = engine_run.validation_ids(records, settings)
    assert len(validation) == 2
    for p_full, p in zip(full['problems'], cache['problems']):
        assert torch.equal(p['all_action_losses'], full['action_losses'][p_full['row_start']:p_full['row_end']])
        assert p['imitation_history_depths'] == p_full['imitation_history_depths']
        rows = row_dicts(cache)[p['row_start']:p['row_end']]
        kept = [r['reference_index'] for r in rows]
        weights = cache['weights'][p['row_start']:p['row_end']]
        assert torch.equal(cache['features'][p['row_start']:p['row_end']],
                           full['features'][p_full['row_start']:p_full['row_end']][kept])
        n = len(p['reference_token_ids'])
        if p['id'] in validation:
            assert kept == list(range(n)) and torch.all(weights == 1)
            continue
        if mode == 'uniform':
            assert torch.all(weights == 2)
        else:
            losses = p['all_action_losses']
            depths = p['imitation_history_depths'][-n:]
            important = [i for i in range(n) if depths[i] == 2 or abs(float(losses[i, 0] - losses[i, 1])) >= 0.5]
            assert set(important) <= set(kept)
            for i, w in zip(kept, weights.tolist()):
                assert w == (1.0 if i in important else 2.0)
    # Sampling is deterministic per problem.
    again = tmp_path / f'{mode}_again'
    engine_run.collect(collect_args(model_dir, refs, again, **options))
    assert torch.equal(load(again / 'cache.pt')['weights'], cache['weights'])
    assert row_dicts(load(again / 'cache.pt')) == row_dicts(cache)
    engine_run.verify(SimpleNamespace(model=str(model_dir), cache=out / 'cache.pt', run_dir=None, references=None,
                                      shard='0/1', device='cpu', max_problems=0))
    report = json.loads((out / 'cache.verification.json').read_text())
    assert report['verified_rows'] == sum(len(p['reference_token_ids']) for p in cache['problems'])
    assert report['verified_feature_rows'] == len(row_dicts(cache))
    engine_run.verify(SimpleNamespace(model=str(model_dir), cache=None, run_dir=out, references=refs,
                                      shard='1/2', device='cpu', max_problems=0))
    report = json.loads((out / 'verification.shard1of2.json').read_text())
    assert report['verified_problems'] == 3


def test_row_view_normalization_and_weighted_loss():
    torch.manual_seed(0)
    states = torch.randn(50, 7).half()
    index = torch.tensor([3, 9, 1, 40, 22, 17])
    view = train_sweep.RowView(states, index)
    assert len(view) == 6
    assert torch.equal(view[torch.tensor([2, 0])], states[index][torch.tensor([2, 0])])
    assert torch.equal(view[:, -2], states[index][:, -2])
    assert torch.equal(torch.cat(list(view.split(4))), states[index])
    mean, scale = train_sweep.normalization(view)
    torch.testing.assert_close(mean, states[index].float().mean(0), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(scale, states[index].float().std(0, unbiased=False), rtol=1e-4, atol=1e-5)
    logits, losses = torch.randn(6), torch.rand(6, 2)
    torch.testing.assert_close(train_sweep.weighted_bandit_loss(logits, losses, .1, torch.ones(6)),
                               bandit_loss(logits, losses, .1))


@pytest.mark.parametrize('low_memory', [False, True])
def test_train_sweep_on_weighted_cache(setup, tmp_path, monkeypatch, low_memory):
    model_dir, refs = setup
    out = tmp_path / 'smart'
    engine_run.collect(collect_args(model_dir, refs, out, keep_mode='smart', keep_rate=0.5,
                                    smart_gap_cutoff=0.5, validation_fraction=0.1))
    argv = ['train_sweep', '--cache', str(out / 'cache.pt'), '--output-dir', str(out / 'training'),
            '--penalties', '0', '0.1', '--epochs', '2', '--patience', '2', '--threads', '1']
    monkeypatch.setattr(sys, 'argv', argv + (['--low-memory'] if low_memory else []))
    train_sweep.main()
    summary = json.loads((out / 'training' / 'summary.json').read_text())
    assert summary['status'] == 'complete' and summary['paired_tokens'] == len(row_dicts(load(out / 'cache.pt')))


def test_int8_storage_matches_tested_quantization():
    from .core import dequantize_features, quantize_features
    from .sampling_study import quantize_rows
    torch.manual_seed(1)
    spread = torch.tensor([50.] * 16 + [1.] * 16 + [0.01] * 16 + [3.] * 2)
    x = (torch.randn(200, 3 * 16 + 2) * spread).half()
    q, scales, tail = quantize_features(x)
    assert q.dtype == torch.int8 and scales.shape == (200, 3) and torch.equal(tail, x[:, -2:])
    expected, _ = quantize_rows(x, 'int8')
    assert torch.equal(dequantize_features(q, scales, tail), expected)
    again = quantize_features(x.clone())
    assert torch.equal(again[0], q) and torch.equal(again[1], scales)


@pytest.mark.parametrize('mode', ['all', 'uniform'])
def test_int8_collection_merge_verify_train_audit(setup, tmp_path, monkeypatch, mode):
    from . import audit_results
    from .core import FeatureStore, dequantize_features, quantize_features
    model_dir, refs = setup
    full_dir, out = tmp_path / 'full', tmp_path / f'int8_{mode}'
    engine_run.collect(collect_args(model_dir, refs, full_dir))
    options = dict(feature_storage='int8', validation_fraction=0.34)
    if mode == 'uniform':
        options.update(keep_mode='uniform', keep_rate=0.5)
    for k in (0, 1):
        engine_run.collect(collect_args(model_dir, refs, out, shard=f'{k}/2', **options))
    engine_run.merge(SimpleNamespace(references=refs, output_dir=out))
    full, cache = load(full_dir / 'cache.pt'), load(out / 'cache.pt')
    assert cache['schema_version'] == 4 and cache['features_q'].dtype == torch.int8
    store = FeatureStore(cache)
    settings = json.loads((out / 'collection.json').read_text())
    validation = engine_run.validation_ids(engine_run.load_references(refs), settings)
    assert len(validation) == 2
    for p_full, p in zip(full['problems'], cache['problems']):
        s, e = p['row_start'], p['row_end']
        kept = [r['reference_index'] for r in row_dicts(cache)[s:e]]
        reference = full['features'][p_full['row_start']:p_full['row_end']][kept]
        got = store[torch.arange(s, e)]
        if p['id'] in validation:
            assert kept == list(range(len(p['reference_token_ids'])))
            assert torch.equal(got, reference) and not cache['row_quantized'][s:e].any()
        else:
            assert torch.equal(got, dequantize_features(*quantize_features(reference)))
            assert cache['row_quantized'][s:e].all()
    engine_run.verify(SimpleNamespace(model=str(model_dir), cache=out / 'cache.pt', run_dir=None, references=None,
                                      shard='0/1', device='cpu', max_problems=0))
    report = json.loads((out / 'cache.verification.json').read_text())
    assert report['verified_feature_rows'] == len(row_dicts(cache))
    engine_run.verify(SimpleNamespace(model=str(model_dir), cache=None, run_dir=out, references=refs,
                                      shard='1/2', device='cpu', max_problems=0))
    argv = ['train_sweep', '--cache', str(out / 'cache.pt'), '--output-dir', str(out / 'training'),
            '--penalties', '0', '0.1', '--epochs', '2', '--patience', '2', '--threads', '1',
            '--validation-fraction', '0.34']
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(ValueError, match='low-memory'):
        train_sweep.main()
    monkeypatch.setattr(sys, 'argv', argv + ['--low-memory'])
    train_sweep.main()
    monkeypatch.setattr(sys, 'argv', ['audit_results', '--run-dir', str(out)])
    audit_results.main()
    assert json.loads((out / 'training' / 'audit.json').read_text())['saved_report_reproduced']


def test_row_columns_roundtrip_and_old_format(setup, tmp_path):
    model_dir, refs = setup
    out = tmp_path / 'run'
    engine_run.collect(collect_args(model_dir, refs, out))
    cache = load(out / 'cache.pt')
    assert 'rows' not in cache and cache['row_columns']['history_sha256'].dtype == torch.uint8
    rows = row_dicts(cache)
    assert len(rows) == len(cache['action_losses'])
    shards = [load(engine_run.shard_path(out, p['id'])) for p in cache['problems']]
    assert rows == [r for shard in shards for r in shard['rows']]
    old = {k: v for k, v in cache.items() if k != 'row_columns'}
    old['rows'] = rows
    for key, value in row_table(old).items():
        assert torch.equal(value, cache['row_columns'][key]), key
    assert json.loads((out / 'collection.json').read_text())['model'] == 'model'
