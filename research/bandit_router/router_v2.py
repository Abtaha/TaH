"""Routers on v2 inputs: the bandit MLP (core.BanditRouter) or the checkpoint decider's architecture.

`DeciderRouter` is the TaH checkpoint's `MLPIterDecider` network (input projections, then 6
residual blocks of width 256 with expansion 4) in float32, reading the decider's own inputs
(hidden layers 0, 7, 13, 20, 26 and the top-100 depth-1 logits, unnormalized, as the paper).
It can start from the checkpoint's trained weights (`init='decider'`): its score is then the
decider's raw logit, so before training it ranks tokens as imitation does (up to bf16 vs
float32 rounding) and the bandit objective starts from the paper's decider.
"""
import json
from pathlib import Path

import torch
from torch import nn

from .core import BanditRouter
from .data_v2 import DECIDER_LAYERS


def decider_settings(model_dir):
    payload = torch.load(Path(model_dir) / 'iter_decider.bin', map_location='cpu', weights_only=True)
    if payload.get('class') != 'MLPIterDecider':
        raise ValueError('the checkpoint decider is not an MLPIterDecider')
    return payload


class DeciderRouter(nn.Module):
    def __init__(self, init_args, dropout=None):
        super().__init__()
        from tah.engine.decider import MLPIterDecider
        args = dict(init_args)
        if tuple(args['hidden_states_layer_nums']) != DECIDER_LAYERS or args.get('normalize_input'):
            raise ValueError('expected the TaH-plus decider layout (layers 0,7,13,20,26, no input normalization)')
        if dropout is not None:
            args['dropout_rate'] = dropout
        self.init_args = args
        self.net = MLPIterDecider(**args, dtype=torch.float32)
        self.hidden_width = args['hidden_states_size'] * len(args['hidden_states_layer_nums'])

    def forward(self, x):
        x = x.float()
        hidden, top = x[:, :self.hidden_width], x[:, self.hidden_width:]
        joined = self.net.combined_projection(torch.cat((hidden, self.net.logits_projection(top)), -1))
        return self.net.backbone(joined).squeeze(-1)

    def load_decider(self, payload):
        state = {k: v.float() for k, v in payload['state_dict'].items()}
        self.net.load_state_dict(state)


def build_router(kind, feature_dim, spec, *, width=64, depth=1, dropout=0.0, expansion=1, decider=None):
    if kind == 'bandit':
        return BanditRouter(feature_dim, width, depth=depth, dropout=dropout, expansion=expansion)
    if kind == 'decider':
        want = dict(layers=list(DECIDER_LAYERS), tail=False, topk_logits=True, scalars=[])
        if spec != want:
            raise ValueError(f'the decider router reads exactly {want}')
        return DeciderRouter(decider['init_args'], dropout=dropout)
    raise ValueError(f'unknown router {kind!r}')


def router_v2_from_checkpoint(checkpoint):
    """Rebuild a train_v2 router in eval mode."""
    if checkpoint.get('schema') != 'router_v2':
        raise ValueError('not a train_v2 checkpoint')
    kind = checkpoint['router']
    if kind == 'bandit':
        router = BanditRouter(checkpoint['feature_dim'], checkpoint['width'], depth=checkpoint['depth'],
                              dropout=checkpoint['dropout'], expansion=checkpoint['expansion'])
    else:
        router = DeciderRouter(checkpoint['decider_init_args'])
    router.load_state_dict(checkpoint['state_dict'])
    return router.eval()


def describe(router):
    return dict(parameters=sum(p.numel() for p in router.parameters()), module=type(router).__name__)


if __name__ == '__main__':  # parameter count of the decider-shaped router
    import sys
    payload = decider_settings(sys.argv[1])
    print(json.dumps(describe(DeciderRouter(payload['init_args']))))
