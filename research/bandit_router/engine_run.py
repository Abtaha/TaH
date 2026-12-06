"""Collect, replay and generate with the TaH v1 inference engine."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .collect_large import atomic_save
from .core import (FeatureStore, digest, problem_split, quantize_features, row_dicts,
                   rows_to_columns, router_from_checkpoint)
from .engine import EnginePairs, EngineRoutingDecider
from .run import load_references


def source_hashes():
    paths = sorted(Path('tah/engine').glob('*.py')) + [Path(__file__), Path(__file__).with_name('engine.py'), Path(__file__).with_name('core.py'),
                                                       Path(__file__).with_name('engine_batch.py')]
    return {str(p.relative_to(Path.cwd()) if p.is_absolute() else p):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


MODEL_FILE_SUFFIXES = ('.safetensors', '.bin', '.json', '.txt', '.jinja')


def model_hashes(path):
    """SHA-256 of the files that define the checkpoint: weights, decider, configs, tokenizer.

    Hugging Face download caches (.cache/) and evaluation outputs (eval_results/) inside
    the directory are ignored, so the same checkpoint hashes identically on every machine.
    """
    root = Path(path)
    paths = sorted(q for q in root.rglob('*') if q.is_file() and q.suffix in MODEL_FILE_SUFFIXES
                   and not {'.cache', 'eval_results'} & set(q.relative_to(root).parts))
    if not paths:
        raise ValueError('Expected a local checkpoint directory')
    result = {}
    for p in paths:
        h = hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b''):
                h.update(block)
        result[str(p.relative_to(path))] = h.hexdigest()
    return result


def load_engine_model(args):
    from tah.engine.model import EagerTaHModel
    from transformers import AutoTokenizer
    model = EagerTaHModel.from_pretrained(args.model, device=args.device).eval().requires_grad_(False)
    if model.max_iter != 2:
        raise ValueError('Expected a depth-2 TaH checkpoint')
    (model.eval_iter_decider or model.iter_decider).threshold.data.fill_(args.imitation_threshold)
    return model, AutoTokenizer.from_pretrained(args.model)


def parse_shard(text):
    k, n = (int(x) for x in str(text).split('/'))
    if not 0 <= k < n:
        raise ValueError(f'Invalid shard {text!r}; expected k/n with 0 <= k < n')
    return k, n


def shard_path(root, record_id):
    return root / 'shards' / (digest(record_id)[:20] + '.pt')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + f'.{time.time_ns()}.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def validation_ids(records, settings):
    if settings['keep_mode'] == 'all' and settings['feature_storage'] == 'float16':
        return set()
    _, validation = problem_split(records, settings['seed'], settings['validation_fraction'])
    return {r['id'] for r, v in zip(records, validation) if v}


def keep_rows(record, depths, losses, settings, validation):
    """Rows whose features are saved, and their inverse inclusion probabilities.

    Validation problems are sampled uniformly (weight 1, so unweighted metrics stay
    unbiased). Training rows: 'uniform' keeps each with keep_rate; 'smart' keeps every
    imitation continuation and every |loss_STOP - loss_CONTINUE| >= smart_gap_cutoff,
    plus a keep_rate sample of the rest. Sampling is seeded per problem.
    """
    n = len(depths)
    mode = settings['keep_mode']
    if mode == 'all':
        return torch.ones(n, dtype=torch.bool), torch.ones(n)
    generator = torch.Generator().manual_seed(int(digest([settings['seed'], record['id']])[:15], 16))
    draw = torch.rand(n, generator=generator)
    if record['id'] in validation:
        return draw < settings['validation_keep_rate'], torch.ones(n)
    rate = settings['keep_rate']
    keep, weights = draw < rate, torch.full((n,), 1.0 / rate)
    if mode == 'smart':
        important = torch.tensor(depths) == 2
        important |= (losses[:, 0] - losses[:, 1]).abs() >= settings['smart_gap_cutoff']
        keep |= important
        weights[important] = 1.0
    return keep, weights


def encode_problem(tokenizer, record, max_reference_tokens, max_context):
    prompt = tokenizer.apply_chat_template([dict(role='user', content=record['question'])],
                                            tokenize=True, add_generation_prompt=True)
    reference = tokenizer.encode(record['reference'], add_special_tokens=False)
    if not prompt or len(prompt) > 512 or not 1 <= len(reference) <= max_reference_tokens:
        raise ValueError('Invalid prompt/reference length; refusing truncation')
    if len(prompt) + len(reference) > max_context:
        raise ValueError('Problem exceeds checkpoint context')
    return prompt, reference


def engine_metadata(settings, layers, model):
    return dict(settings, hidden_layers=list(layers), hidden_size=model.config['hidden_size'],
                feature_order='shallow,middle,final,entropy,max_probability', torch_version=str(torch.__version__))


def progress_path(root, shard_k, shard_n):
    return root / ('progress.json' if shard_n == 1 else f'progress.shard{shard_k}of{shard_n}.json')


def finished_rows(path, record, metadata):
    """Row count of an already collected problem, or None if it is not collected yet."""
    if not path.exists():
        return None
    shard = torch.load(path, map_location='cpu', weights_only=True)
    if shard['problem']['id'] != record['id'] or shard['metadata'] != metadata:
        raise ValueError('Mismatched engine shard')
    return len(shard['rows'])


def save_problem(path, record, prompt, reference, prefill, depths, features_all, losses_all,
                 settings, validation, metadata, device_name, problem_started, extra=None):
    """Write one problem's shard; returns the number of saved rows. extra: additional shard keys."""
    tokens = prompt + reference
    first = len(prompt) - 1
    keep, weights = keep_rows(record, depths, losses_all, settings, validation)
    rows = []
    for index in keep.nonzero().squeeze(1).tolist():
        p = first + index
        rows.append(dict(problem_id=record['id'], reference_index=index, position=p,
            input_id=tokens[p], target_id=tokens[p + 1],
            history_sha256=digest(dict(tokens=tokens[:p], depths=prefill + depths[:index])),
            imitation_depth=depths[index]))
    problem = dict(record, prompt_token_ids=prompt, reference_token_ids=reference,
                   imitation_history_depths=prefill + depths, all_action_losses=losses_all)
    saved = dict(action_losses=losses_all[keep], weights=weights[keep], rows=rows, problem=problem,
                 metadata=metadata, collected_on=device_name, seconds=time.perf_counter() - problem_started)
    if settings['feature_storage'] != 'float16' and record['id'] not in validation:
        saved['features_q'], saved['feature_scales'], saved['features_tail'] = quantize_features(features_all[keep])
    else:
        saved['features'] = features_all[keep]
    saved.update(extra or {})
    atomic_save(saved, path)
    return len(rows)


def report_progress(path, shard_k, shard_n, device_name, done, total_problems, rows, tokens_this_run, elapsed,
                    **extra):
    progress = dict(stage='collecting_engine', shard=f'{shard_k}/{shard_n}', device=device_name,
                    completed_problems=done, total_problems=total_problems, rows=rows,
                    tokens_this_run=tokens_this_run, seconds_this_run=elapsed,
                    tokens_per_second=tokens_this_run / elapsed, **extra)
    write_json(path, progress)
    print(json.dumps(progress), flush=True)


COLLECT_DEFAULTS = dict(shard='0/1', keep_mode='all', keep_rate=1.0, smart_gap_cutoff=None,
                        validation_fraction=0.1, validation_keep_rate=1.0, feature_storage='float16',
                        batch_size=1, cuda_graphs=False, kv_pool_gb=None, teacher_dir=None, feature_layers=None)
VERIFY_DEFAULTS = dict(cache=None, run_dir=None, references=None, shard='0/1', max_problems=3, teacher_dir=None)


def collect(args):
    args = SimpleNamespace(**{**COLLECT_DEFAULTS, **vars(args)})  # callers predating sharding
    records = load_references(args.references)
    shard_k, shard_n = parse_shard(args.shard)
    if args.keep_mode != 'all' and not 0 < args.keep_rate < 1:
        raise ValueError('--keep-rate must be in (0, 1) when sampling')
    if args.keep_mode == 'smart' and args.smart_gap_cutoff is None:
        raise ValueError('--smart-gap-cutoff is required for --keep-mode smart')
    if not 0 < args.validation_keep_rate <= 1:
        raise ValueError('--validation-keep-rate must be in (0, 1]')
    if not isinstance(args.batch_size, int) or args.batch_size < 1:
        raise ValueError('--batch-size must be a positive integer')
    batched = args.batch_size != 1 or args.cuda_graphs
    if args.kv_pool_gb is not None and (not batched or args.kv_pool_gb <= 0):
        raise ValueError('--kv-pool-gb must be positive and applies to batched collection only')
    root = args.output_dir
    (root / 'shards').mkdir(parents=True, exist_ok=True)
    sampling = args.keep_mode != 'all'
    settings = dict(backend='tah_engine', model=Path(args.model).name, imitation_threshold=args.imitation_threshold,
        reference_sha256=digest(records), seed=args.seed, max_reference_tokens=args.max_reference_tokens,
        source_sha256=source_hashes(), checkpoint_sha256=model_hashes(args.model),
        history_policy='frozen_imitation', loss2='native_additive_logits',
        feature_storage='float16' if args.feature_storage == 'float16' else 'int8_train_rows_float16_validation',
        truncated=False, collection_cuda_graphs=False, prefill_chunk_size=128,
        host_sync='imitation_decision_per_token_features_per_problem',
        keep_mode=args.keep_mode, keep_rate=args.keep_rate if sampling else 1.0,
        smart_gap_cutoff=args.smart_gap_cutoff if args.keep_mode == 'smart' else None,
        validation_fraction=args.validation_fraction if sampling or args.feature_storage != 'float16' else None,
        validation_keep_rate=args.validation_keep_rate if sampling else 1.0)
    if batched:
        from .engine_batch import HOST_SYNC
        settings.update(collection_batch_size=args.batch_size, collection_cuda_graphs=args.cuda_graphs,
                        host_sync=HOST_SYNC)
    v2 = args.teacher_dir is not None or args.feature_layers is not None
    if v2:
        # Collection v2 (engine_batch_v2): per-token extras and teacher-expected losses; keys absent from v1.
        if args.teacher_dir is None or not batched or args.feature_storage != 'float16':
            raise ValueError('collection v2 needs --teacher-dir, the batched path and float16 features')
        from .engine_batch_v2 import v2_settings
        settings.update(v2_settings(args))
    manifest = root / 'collection.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError('Collection settings changed; use a new directory')
    write_json(manifest, settings)
    validation = validation_ids(records, settings)
    model, tokenizer = load_engine_model(args)
    device_name = torch.cuda.get_device_name(model.device) if model.device.type == 'cuda' else 'cpu'
    mine = [(i, r) for i, r in enumerate(records) if i % shard_n == shard_k]
    if batched:
        from .engine_batch import collect_batched
        from .engine_batch_v2 import collect_batched_v2
        done = (collect_batched_v2 if v2 else collect_batched)(
            args, root=root, mine=mine, settings=settings, validation=validation, model=model,
            tokenizer=tokenizer, device_name=device_name, shard_k=shard_k, shard_n=shard_n)
        finish_collection(args, root, shard_k, shard_n, done)
        return
    # Prompt <=512 plus complete reference <=cap; validate actual lengths below.
    pairs = EnginePairs(model, 2 * (512 + args.max_reference_tokens))
    metadata = engine_metadata(settings, pairs.layers, model)
    progress = progress_path(root, shard_k, shard_n)
    started = time.perf_counter()
    total = done = tokens_this_run = 0
    with torch.inference_mode():
        for _, record in mine:
            path = shard_path(root, record['id'])
            rows = finished_rows(path, record, metadata)
            if rows is not None:
                total += rows
                done += 1
                continue
            prompt, reference = encode_problem(tokenizer, record, args.max_reference_tokens,
                                               model.config['max_position_embeddings'])
            limit = len(prompt) + len(reference)
            tokens = prompt + reference
            sequence = torch.tensor(tokens, device=model.device)
            positions = torch.arange(len(tokens), device=model.device)
            first = len(prompt) - 1
            states, losses, depths = [], [], []
            problem_started = time.perf_counter()
            try:
                prefill = pairs.start(prompt, limit)
                for index in range(len(reference)):
                    p = first + index
                    state, loss, depth = pairs.step_device(sequence[p:p + 1], sequence[p + 1:p + 2], p, positions[p:p + 1])
                    states.append(state.half())
                    losses.append(loss)
                    depths.append(depth)
                features_all = torch.stack(states).cpu()
                losses_all = torch.stack(losses).cpu()
            finally:
                pairs.release()
            total += save_problem(path, record, prompt, reference, prefill, depths, features_all, losses_all,
                                  settings, validation, metadata, device_name, problem_started)
            done += 1
            tokens_this_run += len(reference)
            report_progress(progress, shard_k, shard_n, device_name, done, len(mine), total,
                            tokens_this_run, time.perf_counter() - started)
    finish_collection(args, root, shard_k, shard_n, done)


def finish_collection(args, root, shard_k, shard_n, done):
    if getattr(args, 'teacher_dir', None) is not None:
        # v2 rows are too large for merge's in-RAM matrix; the shards are the dataset.
        print(json.dumps(dict(stage='shard_complete', shard=f'{shard_k}/{shard_n}', problems=done,
                              note='collection v2: no cache.pt; shards are the dataset')), flush=True)
    elif shard_n == 1:
        merge(SimpleNamespace(references=args.references, output_dir=root))
    else:
        print(json.dumps(dict(stage='shard_complete', shard=f'{shard_k}/{shard_n}', problems=done)), flush=True)


def merge(args):
    """Combine per-problem shards (from any number of workers or machines) into cache.pt.

    Two passes and a preallocated feature matrix keep peak memory near the cache size.
    """
    from collections import Counter
    records = load_references(args.references)
    root = args.output_dir
    settings = json.loads((root / 'collection.json').read_text())
    if settings['reference_sha256'] != digest(records):
        raise ValueError('references.jsonl differs from the collection settings')
    paths = [shard_path(root, r['id']) for r in records]
    missing = [r['id'] for r, path in zip(records, paths) if not path.exists()]
    if missing:
        raise ValueError(f'{len(missing)} of {len(records)} problems are not collected yet, e.g. {missing[:3]}')
    metadata, plain_rows, quant_rows, dim, layers = None, 0, 0, None, None
    for record, path in zip(records, paths):
        shard = torch.load(path, map_location='cpu', weights_only=True)
        if shard['problem']['id'] != record['id']:
            raise ValueError(f'Shard {path.name} holds the wrong problem')
        if metadata is None:
            metadata = shard['metadata']
            if any(metadata.get(k) != v for k, v in settings.items()):
                raise ValueError('Shard metadata differs from collection.json')
        elif shard['metadata'] != metadata:
            raise ValueError(f'Shard metadata differs for problem {record["id"]}')
        if 'features_q' in shard:
            quant_rows += len(shard['rows'])
            dim, layers = shard['features_q'].shape[1] + 2, shard['feature_scales'].shape[1]
        else:
            plain_rows += len(shard['rows'])
            dim = shard['features'].shape[1]
    total = plain_rows + quant_rows
    features = torch.empty(plain_rows, dim, dtype=torch.float16)
    if quant_rows:
        features_q = torch.empty(quant_rows, dim - 2, dtype=torch.int8)
        scales = torch.empty(quant_rows, layers)
        tails = torch.empty(quant_rows, 2, dtype=torch.float16)
        quantized = torch.zeros(total, dtype=torch.bool)
        slot = torch.empty(total, dtype=torch.long)
    losses = torch.empty(total, 2)
    weights = torch.ones(total)
    columns = None
    problems, devices = [], Counter()
    plain_at = quant_at = filled = 0
    for number, (record, path) in enumerate(zip(records, paths)):
        shard = torch.load(path, map_location='cpu', weights_only=True)
        n = len(shard['rows'])
        start, end = filled, filled + n
        filled = end
        part = rows_to_columns(shard['rows'], number)
        if columns is None:
            columns = {k: torch.empty((total, *v.shape[1:]), dtype=v.dtype) for k, v in part.items()}
        for k, v in part.items():
            columns[k][start:end] = v
        if 'features_q' in shard:
            features_q[quant_at:quant_at + n] = shard['features_q']
            scales[quant_at:quant_at + n] = shard['feature_scales']
            tails[quant_at:quant_at + n] = shard['features_tail']
            quantized[start:end] = True
            slot[start:end] = torch.arange(quant_at, quant_at + n)
            quant_at += n
        else:
            features[plain_at:plain_at + n] = shard['features']
            if quant_rows:
                slot[start:end] = torch.arange(plain_at, plain_at + n)
            plain_at += n
        losses[start:end] = shard['action_losses']
        if 'weights' in shard:
            weights[start:end] = shard['weights']
        problems.append(dict(shard['problem'], row_start=start, row_end=end))
        devices[shard.get('collected_on', 'unknown')] += 1
    # Rows are stored as columns: a list of millions of dicts would need several GB of RAM.
    cache = dict(schema_version=4, features=features, action_losses=losses, weights=weights, row_columns=columns,
                 problems=problems, metadata=metadata, collected_on=dict(devices))
    if quant_rows:
        cache.update(features_q=features_q, feature_scales=scales, features_tail=tails,
                     row_quantized=quantized, row_slot=slot)
    atomic_save(cache, root / 'cache.pt')
    print(json.dumps(dict(stage='cache_complete', problems=len(problems), rows=total,
                          collected_on=dict(devices))), flush=True)


def verify(args):
    """Replay saved histories without branching; compare features and chosen-action losses.

    Run on the machine (GPU type) that collected the selected problems.
    """
    args = SimpleNamespace(**{**VERIFY_DEFAULTS, **vars(args)})
    shard_k, shard_n = parse_shard(args.shard)
    if args.cache is not None:
        saved = torch.load(args.cache, map_location='cpu', weights_only=True)
        meta = saved['metadata']
        indices = [i for i in range(len(saved['problems'])) if i % shard_n == shard_k][:args.max_problems or None]
        items, store = [], FeatureStore(saved)
        for i in indices:
            problem = saved['problems'][i]
            s, e = problem['row_start'], problem['row_end']
            items.append((problem, store.raw(s, e), saved['action_losses'][s:e], row_dicts(saved, s, e)))
        report_path = args.cache.with_suffix('.verification.json')
    else:
        if args.run_dir is None or args.references is None:
            raise ValueError('verify needs --cache, or --run-dir with --references')
        records = load_references(args.references)
        selected = [r for i, r in enumerate(records) if i % shard_n == shard_k][:args.max_problems or None]
        items, meta = [], None
        shards = []
        for record in selected:
            shard = torch.load(shard_path(args.run_dir, record['id']), map_location='cpu', weights_only=True)
            meta = meta or shard['metadata']
            if shard['metadata'] != meta:
                raise ValueError('Mixed shard metadata')
            shards.append((shard['problem'], shard))
            stored = (('int8', shard['features_q'], shard['feature_scales']) if 'features_q' in shard
                      else ('float16', shard['features']))
            items.append((shard['problem'], stored, shard['action_losses'], shard['rows']))
        name = 'verification.json' if shard_n == 1 else f'verification.shard{shard_k}of{shard_n}.json'
        report_path = args.run_dir / name
    if meta['backend'] != 'tah_engine' or meta['source_sha256'] != source_hashes():
        raise ValueError('Engine collection provenance differs from replay')
    if Path(meta['model']).name != Path(args.model).name or meta['checkpoint_sha256'] != model_hashes(args.model):
        raise ValueError('--model is not the checkpoint used for collection (name or file hashes differ)')
    model, _ = load_engine_model(SimpleNamespace(model=args.model, device=args.device,
                                                 imitation_threshold=meta['imitation_threshold']))
    device_name = torch.cuda.get_device_name(model.device) if model.device.type == 'cuda' else 'cpu'
    if 'token_scalars' in meta:
        if args.cache is not None or args.teacher_dir is None:
            raise ValueError('collection v2 is verified from --run-dir shards with --teacher-dir')
        from .engine_batch_v2 import verify_batched_v2
        report = dict(backend='tah_engine', shard=f'{shard_k}/{shard_n}', device=device_name,
                      **verify_batched_v2(model, meta, shards, args.teacher_dir))
        report_path.write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        return
    if meta.get('collection_batch_size', 1) != 1 or meta.get('collection_cuda_graphs'):
        from .engine_batch import verify_batched
        report = dict(backend='tah_engine', shard=f'{shard_k}/{shard_n}', device=device_name,
                      **verify_batched(model, meta, items))
        report_path.write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        return
    native = model.eval_iter_decider or model.iter_decider
    model.iter_decider = model.eval_iter_decider = EngineRoutingDecider(
        native, meta['hidden_layers'], policy='imitation')
    pool = EnginePairs(model, 2 * (512 + meta['max_reference_tokens']))
    checked = features_checked = 0
    with torch.inference_mode():
        for problem, saved_features, saved_losses, saved_rows in items:
            prompt, reference = problem['prompt_token_ids'], problem['reference_token_ids']
            kept = {row['reference_index']: j for j, row in enumerate(saved_rows)}
            all_losses = problem.get('all_action_losses')
            try:
                history = pool.start(prompt, len(prompt) + len(reference))
                prefix, current = prompt[:-1].copy(), prompt[-1]
                for index, target in enumerate(reference):
                    j = kept.get(index)
                    if j is not None:
                        assert saved_rows[j]['history_sha256'] == digest(dict(tokens=prefix, depths=history))
                    # Independent unbranched native forward_chunk path.
                    output = model.forward_chunk([current], pool.pool, pool.request,
                        start_position=len(prefix), hidden_positions=[0], decode=True)
                    depth = int(output.iter_count.item())
                    assert depth == problem['imitation_history_depths'][len(prefix)]
                    if j is not None:
                        assert depth == saved_rows[j]['imitation_depth']
                        replayed = output.decider_hidden[0, 0].cpu().to(torch.float16)
                        if saved_features[0] == 'float16':
                            expected_hidden = saved_features[1][j, :-2].reshape(len(meta['hidden_layers']), -1)
                            torch.testing.assert_close(replayed, expected_hidden, rtol=0, atol=0)
                        else:
                            # Quantize the replayed float16 hidden states exactly as at collection.
                            row = torch.cat((replayed.reshape(1, -1), torch.zeros(1, 2, dtype=torch.float16)), 1)
                            q, scales, _ = quantize_features(row, len(meta['hidden_layers']))
                            assert torch.equal(q[0], saved_features[1][j]) and torch.equal(scales[0], saved_features[2][j])
                        features_checked += 1
                    expected_loss = all_losses[index, depth - 1] if all_losses is not None else saved_losses[j, depth - 1]
                    loss = F.cross_entropy(output.logits.float(), torch.tensor([target], device=model.device))
                    torch.testing.assert_close(loss.cpu(), expected_loss, rtol=1e-5, atol=1e-5)
                    prefix.append(current)
                    history.append(depth)
                    current = target
                    checked += 1
                assert history == problem['imitation_history_depths']
            finally:
                pool.release()
    device_name = torch.cuda.get_device_name(model.device) if model.device.type == 'cuda' else 'cpu'
    report = dict(backend='tah_engine', shard=f'{shard_k}/{shard_n}', device=device_name,
                  verified_rows=checked, verified_feature_rows=features_checked, verified_problems=len(items),
                  fixed_history_replay='passed', imitation_action_losses='passed',
                  depth1_hidden_features='bit_exact_at_storage_dtype',
                  note='Unbranched native forward_chunk replay; counterfactual isolation also tested on tiny CPU models.')
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def generate(args):
    from tah.engine import TaHEngine, Request, SamplingParams
    from transformers import AutoTokenizer
    checkpoint = torch.load(args.router, map_location='cpu', weights_only=True)
    meta = checkpoint['cache_metadata']
    if Path(meta['model']).name != Path(args.model).name or \
            meta.get('checkpoint_sha256', model_hashes(args.model)) != model_hashes(args.model):
        raise ValueError('Router/checkpoint model mismatch')
    router = router_from_checkpoint(checkpoint)
    router = router.to(args.device).eval().requires_grad_(False)
    threshold = float(checkpoint['report']['entropy_threshold']) if args.policy == 'entropy' else checkpoint['threshold']

    def factory(model):
        native = model.eval_iter_decider or model.iter_decider
        native.threshold.data.fill_(meta['imitation_threshold'])
        return EngineRoutingDecider(native, meta['hidden_layers'], args.policy, router, threshold,
                                    checkpoint.get('logit_threshold'))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt = tokenizer.apply_chat_template([dict(role='user', content=args.prompt)], tokenize=True, add_generation_prompt=True)
    with TaHEngine(args.model, device=args.device, max_batch_size=1, graph_batch_sizes=[1],
                   host_swap_bytes=0, overlap=False, decider_factory=factory) as engine:
        started = time.perf_counter()
        result = engine.generate([Request(prompt, args.max_tokens, args.seed)], SamplingParams(temperature=0))[0]
        if engine.device.type == 'cuda':
            torch.cuda.synchronize()
        report = dict(backend='tah_engine', policy=args.policy, prompt=args.prompt, output=result.text,
            token_ids=result.token_ids, depths=result.generated_pass_counts, prompt_depths=result.prompt_pass_counts,
            finish_reason=result.finish_reason, seconds=time.perf_counter() - started,
            prefill_policy=args.policy, engine_run=engine.last_run, source_sha256=source_hashes(),
            router_sha256=hashlib.sha256(args.router.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ('output', 'token_ids', 'depths', 'prompt_depths', 'source_sha256')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    c = commands.add_parser('collect')
    c.add_argument('--references', type=Path, required=True)
    c.add_argument('--output-dir', type=Path, required=True)
    c.add_argument('--max-reference-tokens', type=int, default=1024)
    c.add_argument('--shard', default='0/1', help='k/n: collect problems whose index %% n == k')
    c.add_argument('--keep-mode', choices=['all', 'uniform', 'smart'], default='all')
    c.add_argument('--keep-rate', type=float, default=1.0)
    c.add_argument('--smart-gap-cutoff', type=float, default=None)
    c.add_argument('--validation-fraction', type=float, default=0.1,
                   help='must match train_sweep --validation-fraction (used only when sampling)')
    c.add_argument('--validation-keep-rate', type=float, default=1.0)
    c.add_argument('--feature-storage', choices=['float16', 'int8'], default='float16',
                   help='int8: training rows stored as int8 with per-row, per-layer scales; validation stays float16')
    c.add_argument('--batch-size', type=int, default=1,
                   help='problems computed per step in one process (1: the original per-problem path)')
    c.add_argument('--cuda-graphs', action='store_true', help='replay each batched step as one CUDA graph')
    c.add_argument('--kv-pool-gb', type=float, default=None,
                   help='batched: KV pool size in GiB; a problem is admitted when 2 x (prompt + reference) '
                        'slots are free (default: every lane sized for the cap). Not part of the settings.')
    m = commands.add_parser('merge')
    m.add_argument('--references', type=Path, required=True)
    m.add_argument('--output-dir', type=Path, required=True)
    v = commands.add_parser('verify')
    v.add_argument('--cache', type=Path, default=None)
    v.add_argument('--run-dir', type=Path, default=None)
    v.add_argument('--references', type=Path, default=None)
    v.add_argument('--shard', default='0/1')
    v.add_argument('--max-problems', type=int, default=3)
    g = commands.add_parser('generate')
    g.add_argument('--router', type=Path, required=True)
    g.add_argument('--output', type=Path, required=True)
    g.add_argument('--policy', choices=['stop', 'continue', 'imitation', 'entropy', 'bandit'], default='bandit')
    g.add_argument('--prompt', default='What is 17 + 25?')
    g.add_argument('--max-tokens', type=int, default=512)
    for command in (c, v, g):
        command.add_argument('--device', default='cuda:0')
        command.add_argument('--model', default='models/TaH-plus-0.6B')
        command.add_argument('--seed', type=int, default=42)
        command.add_argument('--imitation-threshold', type=float, default=0.9)
    c.add_argument('--teacher-dir', type=Path, default=None,
                   help='collection v2 (engine_batch_v2): teacher.py output for these references')
    c.add_argument('--feature-layers', type=int, nargs='+', default=None,
                   help='collection v2: hidden-state indices stored per sampled row (0 = embeddings)')
    v.add_argument('--teacher-dir', type=Path, default=None, help='needed to verify a collection v2')
    args = p.parse_args()
    if getattr(args, 'max_reference_tokens', 1) < 1 or getattr(args, 'max_tokens', 1) < 1:
        p.error('Token limits must be positive')
    globals()[args.command](args)


if __name__ == '__main__':
    main()
