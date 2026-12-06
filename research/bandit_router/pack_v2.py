"""Pack collection-v2 shards into column files that training can stream from disk.

Collection v2 (`engine_run collect --teacher-dir`) writes one shard per problem and no
cache.pt. This writes, under OUTPUT:

- `packed.json`: settings, field shapes and dtypes, and the problems of each part;
- `PART/rows/<field>.bin`: one record per sampled token (raw little-endian arrays, opened
  with numpy.memmap): `layer_<L>` [N, hidden] float16 for every stored layer, `tail` [N, 2]
  float16 (v1 entropy and max probability), `topk_logits` [N, 100] float16, `scalars`
  [N, len(SCALARS)] float32, `action_losses` [N, 2] float32, `weights` float32, `problem`
  int32 (index into the part's problem list), `reference_index` int32, `imitation_depth` int8;
- `PART/tokens/<field>.bin`: the same per-token values for **every** reference token of
  every problem of the part, problem after problem: `action_losses`, `scalars`,
  `imitation_depth`, `problem`.

Parts: `--split train-validation` (default) gives `train` and `validation`, split as
`train_sweep` and the collector split them (problem_split with the collection's seed and
validation fraction); `--split none` gives one part `all` (a held-out set).

Train rows are written in one seeded random order, so a trainer can read them in large
sequential blocks and still see a random mix: each row goes to a random bucket file, then
each bucket (`--bucket-mb`) is shuffled in RAM and appended. Peak RAM is about two buckets.
Other parts keep problem order. The output depends only on the shards and these settings.
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from .core import digest, problem_split
from .engine_run import shard_path
from .run import load_references

ROW_FIXED = (('tail', '<f2', 2), ('action_losses', '<f4', 2), ('weights', '<f4', None), ('problem', '<i4', None),
             ('reference_index', '<i4', None), ('imitation_depth', 'i1', None))
TOKEN_FIELDS = ('action_losses', 'scalars', 'imitation_depth', 'problem')


def row_dtype(metadata):
    """Structured dtype of one packed row (also the order of the row files)."""
    hidden = metadata['hidden_size']
    fields = [(f'layer_{layer}', '<f2', (hidden,)) for layer in metadata['feature_layers']]
    fields += [('topk_logits', '<f2', (metadata['token_topk_logits'],)),
               ('scalars', '<f4', (len(metadata['token_scalars']),))]
    fields += [(name, kind, (width,)) if width else (name, kind) for name, kind, width in ROW_FIXED]
    return np.dtype(fields)


def token_dtype(metadata):
    return np.dtype([('action_losses', '<f4', (2,)), ('scalars', '<f4', (len(metadata['token_scalars']),)),
                     ('imitation_depth', 'i1'), ('problem', '<i4')])


def shard_records(shard, number, dtype, tokens_dtype):
    """(rows, tokens) structured arrays of one shard; checks it against itself."""
    problem, metadata = shard['problem'], shard['metadata']
    n_prompt, n_ref = len(problem['prompt_token_ids']), len(problem['reference_token_ids'])
    depths = torch.tensor(problem['imitation_history_depths'][n_prompt - 1:], dtype=torch.int8)
    scalars, topk = shard['token_scalars'], shard['token_topk_logits']
    losses_all = problem['all_action_losses']
    if len(depths) != n_ref or scalars.shape[0] != n_ref or topk.shape[0] != n_ref or losses_all.shape[0] != n_ref:
        raise ValueError(f"{problem['id']}: per-token arrays do not match the reference length")
    index = torch.tensor([r['reference_index'] for r in shard['rows']], dtype=torch.long)
    if not torch.equal(shard['action_losses'], losses_all[index]):
        raise ValueError(f"{problem['id']}: row losses differ from the per-token losses")
    if [r['imitation_depth'] for r in shard['rows']] != depths[index].tolist():
        raise ValueError(f"{problem['id']}: row imitation depths differ from the history")
    features, hidden = shard['features'], metadata['hidden_size']
    layers = metadata['feature_layers']
    if features.shape != (len(index), len(layers) * hidden + 2):
        raise ValueError(f"{problem['id']}: feature shape {tuple(features.shape)}")
    rows = np.zeros(len(index), dtype)
    for k, layer in enumerate(layers):
        rows[f'layer_{layer}'] = features[:, k * hidden:(k + 1) * hidden].numpy()
    rows['tail'] = features[:, -2:].numpy()
    rows['topk_logits'] = topk[index].numpy()
    rows['scalars'] = scalars[index].numpy()
    rows['action_losses'] = shard['action_losses'].numpy()
    rows['weights'] = shard['weights'].numpy()
    rows['problem'] = number
    rows['reference_index'] = index.numpy()
    rows['imitation_depth'] = depths[index].numpy()
    tokens = np.zeros(n_ref, tokens_dtype)
    tokens['action_losses'] = losses_all.numpy()
    tokens['scalars'] = scalars.numpy()
    tokens['imitation_depth'] = depths.numpy()
    tokens['problem'] = number
    return rows, tokens


class ColumnWriter:
    """Appends structured records to one raw file per field."""

    def __init__(self, directory, dtype):
        directory.mkdir(parents=True)
        self.dtype, self.count = dtype, 0
        self.files = {name: open(directory / f'{name}.bin', 'wb') for name in dtype.names}

    def write(self, records):
        for name, handle in self.files.items():
            handle.write(np.ascontiguousarray(records[name]).tobytes())
        self.count += len(records)

    def close(self):
        for handle in self.files.values():
            handle.close()


def field_specs(dtype, count):
    return {name: dict(dtype=dtype[name].base.str, shape=[count, *dtype[name].shape]) for name in dtype.names}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True, help='collection v2 output (collection.json, shards/)')
    p.add_argument('--references', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--split', choices=('train-validation', 'none'), default='train-validation')
    p.add_argument('--seed', type=int, default=42, help='order of the packed train rows')
    p.add_argument('--bucket-mb', type=float, default=256)
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    settings = json.loads((args.run_dir / 'collection.json').read_text())
    if 'token_scalars' not in settings:
        raise ValueError('not a collection v2 run (no token_scalars in collection.json)')
    records = load_references(args.references)
    if args.split == 'train-validation':
        train, _ = problem_split(records, settings['seed'], settings['validation_fraction'])
        parts = {'train': [r for r, t in zip(records, train) if t], 'validation': [r for r, t in zip(records, train) if not t]}
    else:
        parts = {'all': records}
    work = args.output_dir.with_name(args.output_dir.name + '.tmp')
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    metadata = dtype = tokens_dtype = None
    manifest = dict(schema='bandit_router_packed_v2', run_dir=str(args.run_dir), references=str(args.references),
                    references_sha256=digest([r['id'] for r in records]), split=args.split, seed=args.seed,
                    bucket_mb=args.bucket_mb, parts={})
    for part, part_records in parts.items():
        if not part_records:
            raise ValueError(f'part {part} has no problems')
        shuffle = part == 'train'
        rows_dir, tokens_dir = work / part / 'rows', work / part / 'tokens'
        problems, buckets, bucket_files = [], None, None
        tokens_writer = rows_writer = None
        for number, record in enumerate(part_records):
            shard = torch.load(shard_path(args.run_dir, record['id']), map_location='cpu', weights_only=True)
            if shard['problem']['id'] != record['id']:
                raise ValueError(f"shard of {record['id']} holds {shard['problem']['id']}")
            if metadata is None:
                metadata = shard['metadata']
                dtype, tokens_dtype = row_dtype(metadata), token_dtype(metadata)
                manifest['metadata'] = metadata
            elif shard['metadata'] != metadata:
                raise ValueError(f"{record['id']}: shard metadata differs from the first shard")
            rows, tokens = shard_records(shard, number, dtype, tokens_dtype)
            if tokens_writer is None:
                tokens_writer = ColumnWriter(tokens_dir, tokens_dtype)
                if shuffle:
                    (work / part / 'buckets').mkdir()
                    estimate = sum(r.get('reference_tokens', len(r['reference'])) for r in part_records)  # characters bound tokens
                    rate = settings['keep_rate'] if settings['keep_mode'] == 'uniform' else 1.0
                    expected_bytes = max(1, estimate) * rate * dtype.itemsize
                    buckets = max(1, math.ceil(expected_bytes / (args.bucket_mb * 2 ** 20)))
                    bucket_files = [open(work / part / 'buckets' / f'{b}.bin', 'wb', buffering=1 << 18)
                                    for b in range(buckets)]
                    generator = np.random.default_rng([args.seed, 0])
                else:
                    rows_writer = ColumnWriter(rows_dir, dtype)
            tokens_writer.write(tokens)
            if shuffle:
                target = generator.integers(buckets, size=len(rows))
                for b in np.unique(target):
                    bucket_files[b].write(rows[target == b].tobytes())
            else:
                rows_writer.write(rows)
            problems.append(dict(id=record['id'], reference_tokens=len(tokens), rows=len(rows)))
            if (number + 1) % 500 == 0:
                print(json.dumps(dict(stage='pack', part=part, problems=number + 1, of=len(part_records))), flush=True)
        tokens_writer.close()
        if shuffle:
            for handle in bucket_files:
                handle.close()
            rows_writer = ColumnWriter(rows_dir, dtype)
            for b in range(buckets):
                path = work / part / 'buckets' / f'{b}.bin'
                data = np.fromfile(path, dtype)
                rows_writer.write(data[np.random.default_rng([args.seed, 1, b]).permutation(len(data))])
                path.unlink()
            (work / part / 'buckets').rmdir()
        rows_writer.close()
        manifest['parts'][part] = dict(problems=problems, rows=rows_writer.count, tokens=tokens_writer.count,
                                       shuffled_rows=shuffle, buckets=buckets,
                                       row_fields=field_specs(dtype, rows_writer.count),
                                       token_fields=field_specs(tokens_dtype, tokens_writer.count))
        print(json.dumps(dict(stage='part_complete', part=part, problems=len(problems), rows=rows_writer.count,
                              tokens=tokens_writer.count)), flush=True)
    (work / 'packed.json').write_text(json.dumps(manifest, indent=2))
    work.rename(args.output_dir)
    print(json.dumps(dict(stage='packed', output=str(args.output_dir))), flush=True)


if __name__ == '__main__':
    main()
