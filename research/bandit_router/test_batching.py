"""Batched paired step and lane scheduler: batch-1 equality, lane independence, collection."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from tah.engine.model import EagerTaHModel
from tah.engine.tests.test_model import reference
from . import engine_batch, engine_run
from .engine import EnginePairs
from .engine_batch import BatchedEnginePairs
from .test_scaleout import collect_args, load, setup  # noqa: F401  (pytest fixture)

# (prompt, reference) token lists of different lengths; the tiny model has 16 positions.
PROBLEMS = {
    'x': ([3, 7, 11], [13, 17, 19, 23, 29, 31]),
    'a': ([5, 9], [2, 4]),
    'b': ([3, 7, 11, 40], [41, 42, 43, 44, 45, 46, 47, 48]),
    'c': ([60, 61, 62], [63, 64, 65]),
    'd': ([8], [9, 10, 11, 12, 13]),
    'e': ([70, 71, 72, 73, 74], [75, 76, 77, 78]),
}


def tiny_model(tmp_path, threshold):
    torch.set_num_threads(2)
    reference(tmp_path, max_iter=2, label=False)
    model = EagerTaHModel.from_pretrained(tmp_path).eval()
    (model.eval_iter_decider or model.iter_decider).threshold.data.fill_(threshold)
    return model


def run_lanes(pairs, queues):
    """Run per-lane problem queues to completion, refilling a lane as soon as it frees.

    Returns {name: (prefill, depths, features, losses)}.
    """
    queues = [list(q) for q in queues]
    active = [None] * pairs.batch_size
    results = {}
    while any(queues) or any(a is not None for a in active):
        for lane in range(pairs.batch_size):
            if active[lane] is None and queues[lane]:
                name = queues[lane].pop(0)
                prompt, ref = PROBLEMS[name]
                prefill = pairs.start(lane, name, prompt, len(prompt) + len(ref))
                active[lane] = (name, prompt + ref, len(prompt) - 1, prefill, [])
        inputs = []
        for item in active:
            if item is None:
                inputs.append(None)
                continue
            _, tokens, first, _, depths = item
            p = first + len(depths)
            inputs.append((tokens[p], tokens[p + 1], p))
        for lane, depth in enumerate(pairs.step(inputs)):
            if active[lane] is None:
                assert depth is None
                continue
            name, tokens, first, prefill, depths = active[lane]
            depths.append(depth)
            if first + len(depths) == len(tokens) - 1:
                features_all, losses_all = pairs.finish(lane)
                results[name] = (prefill, depths, features_all, losses_all)
                active[lane] = None
    return results


@pytest.fixture(params=[-1., 2., 'mixed'])
def model(request, tmp_path):
    threshold = request.param
    if threshold == 'mixed':
        # Median continuation probability over the test problems: both actions occur.
        model = tiny_model(tmp_path, 0.)
        probabilities = torch.cat([model(torch.tensor(prompt + ref)).continue_probability[0].float()
                                   for prompt, ref in PROBLEMS.values()])
        (model.eval_iter_decider or model.iter_decider).threshold.data.fill_(float(probabilities.median()))
        return model
    return tiny_model(tmp_path, threshold)


def test_batch_one_step_equals_engine_pairs(model):
    single = EnginePairs(model, 64)
    batched = BatchedEnginePairs(model, 1, 8)
    depths_seen = set()
    for name, (prompt, ref) in PROBLEMS.items():
        limit = len(prompt) + len(ref)
        history = single.start(prompt, limit)
        assert batched.start(0, name, prompt, limit) == history
        tokens = prompt + ref
        for index, p in enumerate(range(len(prompt) - 1, len(tokens) - 1)):
            ids, target = torch.tensor([tokens[p]]), torch.tensor([tokens[p + 1]])
            expected_state, expected_losses, expected_depth = single.step_device(ids, target, p)
            # step_device of the batch: same rows, but keep the slot bookkeeping of step().
            state, losses, keep = batched.step_device([(tokens[p], tokens[p + 1], p)])
            assert torch.equal(state[0], expected_state)
            assert torch.equal(losses[0], expected_losses)
            assert (2 if bool(keep[0]) else 1) == expected_depth
            if not bool(keep[0]):
                batched.pool.pop_last(batched.lanes[0].request, 1, p)
            batched.lanes[0].rows += 1
            # Speculative depth-2 KV only for imitation continuations, as in EnginePairs.
            assert (p in batched.lanes[0].request.streams[1].host_positions) == (expected_depth == 2)
            assert batched.lanes[0].request.streams[0].host_positions == \
                single.request.streams[0].host_positions
            assert batched.lanes[0].request.streams[1].host_positions == \
                single.request.streams[1].host_positions
            depths_seen.add(expected_depth)
        single.release()
        batched.finish(0)
    assert batched.release()['owned'] == 0
    if (model.eval_iter_decider or model.iter_decider).threshold.item() not in (-1., 2.):
        assert depths_seen == {1, 2}


def test_batch_one_stored_rows_equal_engine_pairs(model):
    """The stored (fp16 features, losses) of step() are what the batch-1 collector saves."""
    single = EnginePairs(model, 64)
    results = run_lanes(BatchedEnginePairs(model, 1, 8), [list(PROBLEMS)])
    for name, (prompt, ref) in PROBLEMS.items():
        history = single.start(prompt, len(prompt) + len(ref))
        tokens, states, losses = prompt + ref, [], []
        for p in range(len(prompt) - 1, len(tokens) - 1):
            state, loss, depth = single.step(tokens[p], tokens[p + 1], p)
            states.append(state.half())
            losses.append(loss)
            history.append(depth)
        single.release()
        prefill, depths, features_all, losses_all = results[name]
        assert prefill + depths == history
        assert torch.equal(features_all, torch.stack(states))
        assert torch.equal(losses_all, torch.stack(losses))


def test_lane_independence(model):
    """Problem x in lane 0 gives identical outputs whatever its neighbours are, or none."""
    scenarios = [
        [['x'], ['a', 'c', 'e'], ['b']],      # neighbours finish and refill mid-problem
        [['x'], ['d'], ['e', 'a']],            # different neighbours
        [['x'], [], []],                       # idle lanes only
        [['x', 'a'], ['b', 'c'], ['d', 'e']],  # x followed by another problem in its lane
    ]
    outputs = []
    for queues in scenarios:
        pairs = BatchedEnginePairs(model, 3, 8)
        outputs.append(run_lanes(pairs, queues))
        audit = pairs.release()
        assert audit['owned'] == 0 and audit['requests'] == 0
    for name in PROBLEMS:
        runs = [out[name] for out in outputs if name in out]
        for prefill, depths, features_all, losses_all in runs[1:]:
            assert prefill + depths == runs[0][0] + runs[0][1], name
            assert torch.equal(features_all, runs[0][2]), name
            assert torch.equal(losses_all, runs[0][3]), name
    assert sum(name == 'x' for out in outputs for name in out) == 4


def test_idle_lane_cannot_take_input_and_pool_sizing(tmp_path):
    model = tiny_model(tmp_path, .5)
    pairs = BatchedEnginePairs(model, 2, 8)
    assert pairs.pool.capacity == 2 * (2 * (512 + 8) + 2)
    with pytest.raises(RuntimeError, match='without a problem'):
        pairs.step([(3, 7, 0), None])
    with pytest.raises(ValueError, match='lane capacity'):
        pairs.start(0, 'long', [3, 7], 2 + 9)
    pairs.start(0, 'p', [3, 7], 4)
    with pytest.raises(RuntimeError, match='previous problem'):
        pairs.start(0, 'q', [3, 7], 4)
    assert pairs.release()['owned'] == 0


def test_batched_collection_matches_batch_one(setup, tmp_path, monkeypatch):
    model_dir, refs = setup
    single, batched = tmp_path / 'single', tmp_path / 'batched'
    engine_run.collect(collect_args(model_dir, refs, single))
    saves, audits = [], []
    original_save, original_release = engine_run.atomic_save, BatchedEnginePairs.release

    def counting_save(value, path):
        if path.parent.name == 'shards':
            saves.append(path.name)
        original_save(value, path)

    def audited_release(self):
        audits.append(original_release(self))
        return audits[-1]

    monkeypatch.setattr(engine_run, 'atomic_save', counting_save)
    monkeypatch.setattr(BatchedEnginePairs, 'release', audited_release)
    engine_run.collect(collect_args(model_dir, refs, batched, batch_size=3))
    records = engine_run.load_references(refs)
    paths = [engine_run.shard_path(batched, r['id']).name for r in records]
    assert sorted(saves) == sorted(paths)  # each problem collected exactly once
    assert audits[-1]['owned'] == 0 and audits[-1]['requests'] == 0
    settings = json.loads((batched / 'collection.json').read_text())
    assert settings['collection_batch_size'] == 3 and settings['collection_cuda_graphs'] is False
    assert settings['host_sync'] == engine_batch.HOST_SYNC
    assert 'engine_batch.py' in ' '.join(settings['source_sha256'])
    lengths = set()
    for record in records:
        a = load(engine_run.shard_path(single, record['id']))
        b = load(engine_run.shard_path(batched, record['id']))
        lengths.add(len(b['problem']['reference_token_ids']))
        assert b['problem']['imitation_history_depths'] == a['problem']['imitation_history_depths']
        assert b['rows'] == a['rows']
        torch.testing.assert_close(b['features'], a['features'], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(b['action_losses'], a['action_losses'], rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(b['problem']['all_action_losses'], a['problem']['all_action_losses'],
                                   rtol=1e-3, atol=1e-3)
        assert b['metadata'] == dict(a['metadata'], collection_batch_size=3, host_sync=engine_batch.HOST_SYNC,
                                     source_sha256=b['metadata']['source_sha256'])
    assert len(lengths) > 1
    cache = load(batched / 'cache.pt')
    assert [p['id'] for p in cache['problems']] == [r['id'] for r in records]

    # Restart: finished problems are skipped; re-collected ones are bit-identical,
    # although their lane neighbours differ from the first run.
    before = {p: load(batched / 'shards' / p) for p in paths}
    for p in paths[1:3]:
        (batched / 'shards' / p).unlink()
    saves.clear()
    engine_run.collect(collect_args(model_dir, refs, batched, batch_size=3))
    assert sorted(saves) == sorted(paths[1:3])
    for p in paths:
        after = load(batched / 'shards' / p)
        for key in ('features', 'action_losses', 'weights', 'rows', 'metadata'):
            assert (torch.equal(after[key], before[p][key]) if isinstance(after[key], torch.Tensor)
                    else after[key] == before[p][key]), key
        assert torch.equal(after['problem']['all_action_losses'], before[p]['problem']['all_action_losses'])
        assert after['problem']['imitation_history_depths'] == before[p]['problem']['imitation_history_depths']
    saves.clear()
    engine_run.collect(collect_args(model_dir, refs, batched, batch_size=3))
    assert saves == []
    # A different batch size is a different collection.
    with pytest.raises(ValueError, match='settings changed'):
        engine_run.collect(collect_args(model_dir, refs, batched, batch_size=2))


def test_batched_sharded_int8_collection_merges(setup, tmp_path):
    model_dir, refs = setup
    out = tmp_path / 'sharded'
    options = dict(feature_storage='int8', keep_mode='uniform', keep_rate=0.5, validation_fraction=0.34, batch_size=2)
    for k in (0, 1):
        engine_run.collect(collect_args(model_dir, refs, out, shard=f'{k}/2', **options))
    engine_run.merge(SimpleNamespace(references=refs, output_dir=out))
    cache = load(out / 'cache.pt')
    assert cache['features_q'].dtype == torch.int8 and len(cache['problems']) == 6


ORIGINAL_SETTINGS_KEYS = {
    'backend', 'model', 'imitation_threshold', 'reference_sha256', 'seed', 'max_reference_tokens',
    'source_sha256', 'checkpoint_sha256', 'history_policy', 'loss2', 'feature_storage', 'truncated',
    'collection_cuda_graphs', 'prefill_chunk_size', 'host_sync', 'keep_mode', 'keep_rate', 'smart_gap_cutoff',
    'validation_fraction', 'validation_keep_rate'}


def test_batch_size_one_keeps_original_settings(setup, tmp_path, monkeypatch):
    model_dir, refs = setup
    for name, extra in (('default', {}), ('explicit', dict(batch_size=1, cuda_graphs=False))):
        out = tmp_path / name
        engine_run.collect(collect_args(model_dir, refs, out, **extra))
        settings = json.loads((out / 'collection.json').read_text())
        assert set(settings) == ORIGINAL_SETTINGS_KEYS
        assert settings['collection_cuda_graphs'] is False
        assert settings['host_sync'] == 'imitation_decision_per_token_features_per_problem'
    a, b = load(tmp_path / 'default' / 'cache.pt'), load(tmp_path / 'explicit' / 'cache.pt')
    assert torch.equal(a['features'], b['features']) and torch.equal(a['action_losses'], b['action_losses'])
    # --cuda-graphs alone uses the batched module with one lane; on CPU it falls back to the
    # eager step (recorded per shard) and reproduces the batch-1 path exactly.
    engine_run.collect(collect_args(model_dir, refs, tmp_path / 'graphs', cuda_graphs=True))
    settings = json.loads((tmp_path / 'graphs' / 'collection.json').read_text())
    assert (settings['collection_batch_size'], settings['collection_cuda_graphs']) == (1, True)
    c = load(tmp_path / 'graphs' / 'cache.pt')
    assert torch.equal(a['features'], c['features']) and torch.equal(a['action_losses'], c['action_losses'])
    shards = list((tmp_path / 'graphs' / 'shards').glob('*.pt'))
    assert shards and all(load(path)['step_path'] == 'eager' for path in shards)
    progress = json.loads((tmp_path / 'graphs' / 'progress.json').read_text())
    assert progress['step_path'] == 'eager' and progress['tokens_computed'] == progress['tokens_this_run']
    with pytest.raises(ValueError, match='batch-size'):
        engine_run.collect(collect_args(model_dir, refs, tmp_path / 'zero', batch_size=0))
    # CLI flags reach collect().
    seen = []
    monkeypatch.setattr(engine_run, 'collect', seen.append)
    base = ['engine_run', 'collect', '--references', str(refs), '--output-dir', str(tmp_path / 'cli')]
    for extra, expected in (([], (1, False)), (['--batch-size', '8', '--cuda-graphs'], (8, True))):
        monkeypatch.setattr(sys, 'argv', base + extra)
        engine_run.main()
        assert (seen[-1].batch_size, seen[-1].cuda_graphs) == expected


def test_step_buffers_and_graph_fallback_on_cpu(tmp_path):
    model = tiny_model(tmp_path, .5)
    pairs = BatchedEnginePairs(model, 3, 8, cuda_graphs=True)
    assert pairs.graph is None and pairs.graph_info['path'] == 'eager'
    assert 'CUDA device' in pairs.graph_info['error']
    assert pairs.inputs.shape == (6, 3) and pairs.inputs.dtype == torch.long
    pairs.start(1, 'x', *PROBLEMS['x'][:1], len(PROBLEMS['x'][0]) + len(PROBLEMS['x'][1]))
    tokens = PROBLEMS['x'][0] + PROBLEMS['x'][1]
    p = len(PROBLEMS['x'][0]) - 1
    before = pairs.features[0].clone(), pairs.features[2].clone()
    pairs.step([None, (tokens[p], tokens[p + 1], p), None])
    # Inputs of the step: ids, targets, positions, depth-1 slots, depth-2 slots, storage rows.
    assert pairs.inputs[:3, 1].tolist() == [tokens[p], tokens[p + 1], p]
    assert pairs.inputs[5].tolist() == [8, 0, 8]  # idle lanes store into the discard row
    assert pairs.lanes[1].rows == 1 and pairs.steps == dict(eager=1, graph=0)
    assert torch.equal(pairs.features[0, :8], before[0][:8]) and torch.equal(pairs.features[2, :8], before[1][:8])
    pairs.finish(1)
    assert pairs.release()['owned'] == 0


@pytest.mark.parametrize('storage', ['float16', 'int8'])
def test_batched_verify_exact_and_detects_changes(setup, tmp_path, storage):
    model_dir, refs = setup
    out = tmp_path / storage
    options = dict(batch_size=3, keep_mode='uniform', keep_rate=0.5, validation_fraction=0.34)
    if storage == 'int8':
        options['feature_storage'] = 'int8'
    engine_run.collect(collect_args(model_dir, refs, out, **options))
    engine_run.verify(SimpleNamespace(model=str(model_dir), cache=out / 'cache.pt', run_dir=None, references=None,
                                      shard='0/1', device='cpu', max_problems=0))
    report = json.loads((out / 'cache.verification.json').read_text())
    cache = load(out / 'cache.pt')
    assert report['verified_problems'] == 6 and report['batch_size'] == 3
    assert report['verified_rows'] == sum(len(p['reference_token_ids']) for p in cache['problems'])
    assert report['features'] == 'bit_exact_at_storage_dtype' and report['step_path'] == 'eager'
    engine_run.verify(SimpleNamespace(model=str(model_dir), cache=None, run_dir=out, references=refs,
                                      shard='1/2', device='cpu', max_problems=0))
    assert json.loads((out / 'verification.shard1of2.json').read_text())['verified_problems'] == 3
    # A changed loss in a shard is caught.
    path = engine_run.shard_path(out, engine_run.load_references(refs)[0]['id'])
    shard = load(path)
    shard['problem']['all_action_losses'][0, 1] += 1e-3
    torch.save(shard, path)
    with pytest.raises(AssertionError, match='action losses differ'):
        engine_run.verify(SimpleNamespace(model=str(model_dir), cache=None, run_dir=out, references=refs,
                                          shard='0/2', device='cpu', max_problems=1))


def test_shared_pool_admission_by_problem_length(setup, tmp_path, monkeypatch):
    """A small shared pool delays admission but never changes results or overflows."""
    model_dir, refs = setup
    full, small = tmp_path / 'full', tmp_path / 'small'
    engine_run.collect(collect_args(model_dir, refs, full, batch_size=3))
    # Tiny model: 2 layers x 2 KV heads x head_dim 8 x 2 (K, V) x 2 bytes = 128 bytes per slot.
    # Room for two problems (each needs 2 x (3 + 3..6) <= 18 slots) besides 3 x 2 idle slots.
    slots = 3 * 2 + 36
    seen, original_start = [], BatchedEnginePairs.start

    def start(self, *args):
        history = original_start(self, *args)
        seen.append(sum(lane is not None for lane in self.lanes))
        assert self.reserved <= self.room and self.pool.free_slots >= 0
        return history

    monkeypatch.setattr(BatchedEnginePairs, 'start', start)
    engine_run.collect(collect_args(model_dir, refs, small, batch_size=3, kv_pool_gb=slots * 128 / 2**30))
    assert max(seen) == 2 and len(seen) == 6  # never three problems at once; each admitted once
    assert json.loads((small / 'collection.json').read_text()) == json.loads((full / 'collection.json').read_text())
    for record in engine_run.load_references(refs):
        a = load(engine_run.shard_path(full, record['id']))
        b = load(engine_run.shard_path(small, record['id']))
        assert torch.equal(a['features'], b['features']) and torch.equal(a['action_losses'], b['action_losses'])
        assert a['rows'] == b['rows'] and a['problem']['imitation_history_depths'] == b['problem']['imitation_history_depths']
    with pytest.raises(ValueError, match='too small for problem'):
        engine_run.collect(collect_args(model_dir, refs, tmp_path / 'tiny', batch_size=3, kv_pool_gb=(6 + 10) * 128 / 2**30))
    with pytest.raises(ValueError, match='batched collection only'):
        engine_run.collect(collect_args(model_dir, refs, tmp_path / 'b1', kv_pool_gb=1.0))
