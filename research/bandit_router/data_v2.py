"""Read packed v2 data (`pack_v2.py`): memory-mapped columns, router inputs, streaming blocks.

Router inputs are chosen by an input spec: hidden layers (any stored subset, in the given
order), the v1 tail (entropy, max probability as float16), the top-100 depth-1 logits and
per-token scalars. Only values known **before** the second pass can be inputs: the scalars
in DECISION_SCALARS. The others (second-pass statistics, teacher losses) are training
targets and diagnostics; asking for them as inputs raises.
"""
import json
from pathlib import Path

import numpy as np
import torch

DECISION_SCALARS = ('entropy_1', 'top1_prob_1', 'top2_prob_1', 'top3_prob_1', 'top4_prob_1', 'top5_prob_1',
                    'decider_probability', 'decider_logit')
DECIDER_LAYERS = (0, 7, 13, 20, 26)
PRESETS = {
    'v1': dict(layers=[1, 14, 28], tail=True, topk_logits=False, scalars=[]),
    'decider': dict(layers=list(DECIDER_LAYERS), tail=False, topk_logits=True, scalars=[]),
    'all': dict(layers=[0, 1, 7, 13, 14, 20, 26, 28], tail=False, topk_logits=True, scalars=list(DECISION_SCALARS)),
    'scalars': dict(layers=[], tail=False, topk_logits=False, scalars=list(DECISION_SCALARS)),
}


def input_spec(preset=None, layers=None, tail=None, topk_logits=None, scalars=None):
    """A preset, optionally overridden field by field."""
    spec = dict(PRESETS[preset]) if preset else dict(layers=[], tail=False, topk_logits=False, scalars=[])
    for key, value in dict(layers=layers, tail=tail, topk_logits=topk_logits, scalars=scalars).items():
        if value is not None:
            spec[key] = list(value) if isinstance(value, (list, tuple)) else value
    bad = [s for s in spec['scalars'] if s not in DECISION_SCALARS]
    if bad:
        raise ValueError(f'not known before the second pass, cannot be router inputs: {bad}')
    if not (spec['layers'] or spec['tail'] or spec['topk_logits'] or spec['scalars']):
        raise ValueError('empty router input')
    return spec


class Part:
    """One part of a packed dataset (train, validation or all)."""

    def __init__(self, root, name):
        self.root, self.name = Path(root), name
        manifest = json.loads((self.root / 'packed.json').read_text())
        self.manifest, self.metadata = manifest, manifest['metadata']
        self.info = manifest['parts'][name]
        self.problems = self.info['problems']
        self.rows = len_rows = self.info['rows']
        self.tokens = self.info['tokens']
        self.scalar_index = {n: i for i, n in enumerate(self.metadata['token_scalars'])}
        self._row_maps, self._token_maps = {}, {}
        if len_rows == 0:
            raise ValueError(f'part {name} has no rows')

    def _map(self, kind, field):
        cache = self._row_maps if kind == 'rows' else self._token_maps
        if field not in cache:
            spec = self.info['row_fields' if kind == 'rows' else 'token_fields'][field]
            cache[field] = np.memmap(self.root / self.name / kind / f'{field}.bin', dtype=np.dtype(spec['dtype']),
                                     mode='r', shape=tuple(spec['shape']))
        return cache[field]

    def row_field(self, field, start=0, end=None):
        return torch.from_numpy(np.array(self._map('rows', field)[start:end]))

    def token_field(self, field, start=0, end=None):
        return torch.from_numpy(np.array(self._map('tokens', field)[start:end]))

    def check_spec(self, spec):
        missing = [layer for layer in spec['layers'] if layer not in self.metadata['feature_layers']]
        if missing:
            raise ValueError(f'layers {missing} are not stored in {self.root}')

    def inputs(self, spec, start=0, end=None, dtype=torch.float16):
        """Router inputs of rows [start, end) as one [n, D] tensor (layers, tail, logits, scalars)."""
        parts = [self.row_field(f'layer_{layer}', start, end) for layer in spec['layers']]
        if spec['tail']:
            parts.append(self.row_field('tail', start, end))
        if spec['topk_logits']:
            parts.append(self.row_field('topk_logits', start, end))
        if spec['scalars']:
            columns = [self.scalar_index[s] for s in spec['scalars']]
            parts.append(self.row_field('scalars', start, end)[:, columns])
        return torch.cat([x.to(dtype) for x in parts], 1)

    def scalar(self, name, start=0, end=None, tokens=False):
        values = (self.token_field if tokens else self.row_field)('scalars', start, end)
        return values[:, self.scalar_index[name]]

    def losses(self, reward, start=0, end=None, tokens=False):
        """[n, 2] action losses: 'reference' (the one reference token) or 'teacher' (teacher-expected)."""
        if reward == 'reference':
            return (self.token_field if tokens else self.row_field)('action_losses', start, end)
        if reward == 'teacher':
            return torch.stack((self.scalar('teacher_loss_1', start, end, tokens),
                                self.scalar('teacher_loss_2', start, end, tokens)), 1)
        raise ValueError(f'unknown reward {reward!r}')

    def blocks(self, block_rows, generator=None):
        """(start, end) blocks covering all rows; random block order when a generator is given."""
        starts = torch.arange(0, self.rows, block_rows)
        if generator is not None:
            starts = starts[torch.randperm(len(starts), generator=generator)]
        return [(int(s), min(int(s) + block_rows, self.rows)) for s in starts]


def input_dim(part, spec):
    hidden = part.metadata['hidden_size']
    return (len(spec['layers']) * hidden + 2 * bool(spec['tail'])
            + part.metadata['token_topk_logits'] * bool(spec['topk_logits']) + len(spec['scalars']))


def normalization(part, spec, rows, block_rows=16384):
    """Per-input mean and population std over the first `rows` rows (train rows are packed in random order)."""
    total = squares = None
    count = 0
    for start, end in part.blocks(block_rows):
        if start >= rows:
            break
        block = part.inputs(spec, start, min(end, rows))
        for x in block.split(1024):  # float64 in small chunks: ~70 MB at 8.3K inputs
            x = x.double()
            total = x.sum(0) if total is None else total + x.sum(0)
            squares = (x * x).sum(0) if squares is None else squares + (x * x).sum(0)
            count += len(x)
    mean = total / count
    return mean.float(), (squares / count - mean * mean).clamp_min(0).sqrt().float().clamp_min(1e-5)
