"""Depth-1 states, isolated counterfactuals, and the proposal's exact objective."""
from contextlib import contextmanager
import copy
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def features(logits, hidden, layers, *, indices=None):
    """HF hidden-state indices: 0 is embeddings, 1 is first transformer layer."""
    if hidden is None or max(layers) >= hidden.shape[-2] or min(layers) < 1:
        raise ValueError("Expected shallow/middle/final transformer hidden states")
    logp = F.log_softmax(logits.float(), dim=-1)
    p = logp.exp()
    entropy = -(p * logp).sum(-1, keepdim=True)
    maximum = p.max(-1, keepdim=True).values
    selected = hidden[..., list(layers), :] if indices is None else hidden.index_select(-2, indices)
    return torch.cat((selected.flatten(-2).float(), entropy, maximum), -1)


class RoutingDecider(nn.Module):
    """Use the wrapper's native forward loop; never reconstruct depth-2 logits."""

    def __init__(self, imitation, layers, policy="imitation", router=None, threshold=0.5, logit_threshold=None):
        super().__init__()
        self.imitation = imitation
        self.layers = tuple(layers)
        # This attribute tells TaH to request all backbone hidden states.
        self.hidden_states_layer_nums = list(layers)
        self.register_buffer("threshold", torch.tensor(float(threshold)))
        self.policy = policy
        self.router = router
        self.logit_threshold = logit_threshold
        self.state = None
        self.imitation_decision = None
        self.branch_cache = None
        self.capture_branch = False
        self.stop_logits = None
        self.stop_cache = None

    def forward(self, logits, iter_depth, all_hidden_states=None, **kwargs):
        if iter_depth >= 2:
            return torch.zeros(logits.shape[:-1], dtype=torch.bool, device=logits.device), torch.full_like(logits[..., 0], -10)
        state = features(logits, all_hidden_states, self.layers)
        decision, original_logits = self.imitation(
            logits=logits, iter_depth=iter_depth, all_hidden_states=all_hidden_states, **kwargs
        )
        self.state = state.detach().clone()
        self.imitation_decision = decision.detach().clone()
        if self.capture_branch:
            self.stop_logits = logits.detach().clone()
            # Cache already contains the current token's depth-1 KV. Snapshot
            # it before the wrapper starts depth 2, only if imitation stops.
            self.stop_cache = fork_cache(self.branch_cache) if not bool(decision.item()) else None
        if self.policy == "imitation":
            return decision, original_logits
        if self.policy in ("stop", "continue"):
            chosen = torch.full_like(decision, self.policy == "continue")
            return chosen, torch.where(chosen, 10.0, -10.0)
        if self.policy == "entropy":
            score = state[..., -2]
        elif self.policy == "bandit":
            policy_logits = self.router(state)
            if self.logit_threshold is not None:
                return policy_logits > self.logit_threshold, policy_logits
            score = policy_logits.sigmoid()
        else:
            raise ValueError(f"Unknown policy: {self.policy}")
        chosen = score > self.threshold
        return chosen, torch.logit(score.clamp(1e-6, 1 - 1e-6)) if self.policy == "bandit" else score


@contextmanager
def override_decider(model, decider):
    original = model.iter_decider, model.eval_iter_decider
    try:
        model.iter_decider = decider
        model.eval_iter_decider = decider
        yield
    finally:
        model.iter_decider, model.eval_iter_decider = original


def fork_cache(cache):
    """Clone every KV tensor and metadata field, including HF cache internals."""
    return copy.deepcopy(cache)


@torch.inference_mode()
def paired_step(model, decider, cache, input_id, target_id):
    """Both branches start before the current token, with identical past routing.

    Only the branch chosen by the frozen imitation decider is committed. The
    losing counterfactual cache is discarded before the next reference token.
    No labels enter model.forward (which otherwise can force continuation).
    """
    states, outputs, decisions = [], [], []
    try:
        for action in ("stop", "continue"):
            decider.policy = action
            output = model(input_ids=input_id, past_key_values=fork_cache(cache), use_cache=True)
            states.append(decider.state.clone())
            decisions.append(decider.imitation_decision.clone())
            outputs.append(output)
        if not torch.equal(states[0], states[1]) or not torch.equal(decisions[0], decisions[1]):
            raise RuntimeError("Counterfactual branches have different depth-1 histories")
        if states[0].shape[0] != 1 or decisions[0].numel() != 1:
            raise ValueError("Tiny cache collector expects one current token in one problem")
        losses = [F.cross_entropy(o.logits[:, -1].float(), target_id.reshape(1)) for o in outputs]
        depth = 2 if bool(decisions[0].item()) else 1
        if [int(o.iter_count.item()) for o in outputs] != [1, 2]:
            raise RuntimeError("STOP/CONTINUE did not execute depths 1/2")
        return states[0][0].cpu(), torch.stack(losses).cpu(), depth, outputs[depth - 1].past_key_values
    finally:
        decider.policy = "imitation"


@torch.inference_mode()
def paired_step_fast(model, decider, cache, input_id, target_id):
    """Share depth 1, then retain its STOP snapshot or native CONTINUE cache.

    The decider callback runs after depth-1 KV writes and before depth 2.
    STOP logits and cache are captured there; CONTINUE uses the wrapper's
    actual accumulated logits. Never commit the forced branch to history.
    """
    from tah.model.causal_cache import TaHCache
    run_cache = fork_cache(cache) if cache is not None else TaHCache().to(model.device)
    decider.branch_cache = run_cache
    decider.capture_branch = True
    decider.policy = "continue"
    try:
        output = model(input_ids=input_id, past_key_values=run_cache, use_cache=True)
        if int(output.iter_count.item()) != 2:
            raise RuntimeError("Forced CONTINUE did not execute depth 2")
        pair = torch.stack((
            F.cross_entropy(decider.stop_logits.float(), target_id.reshape(1)),
            F.cross_entropy(output.logits[:, -1].float(), target_id.reshape(1)),
        ))
        depth = 2 if bool(decider.imitation_decision.item()) else 1
        committed = output.past_key_values if depth == 2 else decider.stop_cache
        return decider.state[0].cpu(), pair.cpu(), depth, committed
    finally:
        decider.capture_branch = False
        decider.branch_cache = decider.stop_cache = decider.stop_logits = None
        decider.policy = "imitation"


class ResidualRouterNet(nn.Module):
    """depth hidden layers: an input layer, then depth - 1 pre-norm residual blocks, then a norm and the output.

    expansion 1: a block is LayerNorm, Linear(width, width), SiLU, Dropout. expansion e > 1: LayerNorm,
    Linear(width, e x width), SiLU, Dropout, Linear(e x width, width), Dropout (the checkpoint decider's
    block shape; it uses GELU).
    """

    def __init__(self, feature_dim, width, depth, dropout, expansion=1):
        super().__init__()
        self.input = nn.Linear(feature_dim, width)

        def block():
            if expansion == 1:
                return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout))
            return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, expansion * width), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(expansion * width, width), nn.Dropout(dropout))
        self.blocks = nn.ModuleList(block() for _ in range(depth - 1))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x):
        x = F.silu(self.input(x))
        for block in self.blocks:
            x = x + block(x)
        return self.output(x)


class BanditRouter(nn.Module):
    """depth 1 is the original one-hidden-layer MLP (same parameters and state_dict keys)."""

    def __init__(self, feature_dim, width=64, depth=1, dropout=0.0, expansion=1):
        super().__init__()
        if depth < 1 or not 0 <= dropout < 1 or expansion < 1 or (depth == 1 and (dropout or expansion != 1)):
            raise ValueError("depth must be >= 1; dropout in [0, 1) and expansion >= 1, both only with depth > 1")
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("scale", torch.ones(feature_dim))
        if depth == 1:
            self.net = nn.Sequential(nn.Linear(feature_dim, width), nn.SiLU(), nn.Linear(width, 1))
        else:
            self.net = ResidualRouterNet(feature_dim, width, depth, dropout, expansion)

    def forward(self, state):
        return self.net((state.float() - self.mean) / self.scale).squeeze(-1)


def router_from_checkpoint(checkpoint):
    """Rebuild a saved router (checkpoints without depth/dropout are depth 1)."""
    router = BanditRouter(checkpoint["feature_dim"], checkpoint["width"], depth=checkpoint.get("depth", 1),
                          dropout=checkpoint.get("dropout", 0.0), expansion=checkpoint.get("expansion", 1))
    router.load_state_dict(checkpoint["state_dict"])
    return router.eval()


def bandit_loss(logits, action_losses, penalty):
    if penalty < 0:
        raise ValueError("Compute penalty must be nonnegative")
    reward = action_losses[:, 0] - action_losses[:, 1] - penalty
    return -(logits.sigmoid() * reward).mean()


def problem_split(records, seed=42, validation_fraction=0.1):
    """Split entire problems; repeated problem text stays in one group."""
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1")
    keys = [digest(" ".join(r["question"].lower().split())) for r in records]
    groups = sorted(set(keys), key=lambda k: digest([seed, k]))
    if len(groups) < 2:
        raise ValueError("Need at least two distinct problems for train/validation")
    n = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction)))
    validation = set(groups[:n])
    return torch.tensor([k not in validation for k in keys]), torch.tensor([k in validation for k in keys])


def calibrate_budget(scores, losses, fraction, penalty=0.0):
    """Calibrate strict score > threshold in O(N log N), respecting score ties.

    Use raw policy logits, so fp32 sigmoid saturation cannot erase rankings.
    Among equally close budgets, use held-out reward to break ties.
    """
    if not 0 <= fraction <= 1 or scores.ndim != 1 or not len(scores):
        raise ValueError("Expected nonempty scores and a budget fraction in [0,1]")
    sorted_scores, order = scores.sort(descending=True)
    _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    eligible = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
    distance = (eligible.float() / len(scores) - fraction).abs()
    candidates = eligible[distance <= distance.min() + 1e-7]
    rewards = losses[:, 0] - losses[:, 1] - penalty
    cumulative = torch.cat((torch.zeros(1), rewards[order].cumsum(0)))
    k = int(candidates[cumulative[candidates].argmax()])
    threshold = float(sorted_scores[k]) if k < len(scores) else float("-inf")
    chosen = scores > threshold
    assert int(chosen.sum()) == k
    return threshold, chosen


def quantize_features(features, layers=3):
    """float16 feature rows -> int8 hidden states, float32 per-row/per-layer scales, float16 tail.

    The tail (entropy, max probability) is kept as is. Deterministic on CPU: the same
    float16 rows always give the same bytes, so replay can check stored rows exactly.
    """
    x = features.float()
    hidden = x[:, :-2].reshape(len(x), layers, (x.shape[1] - 2) // layers)
    scales = hidden.abs().amax(-1).clamp_min(1e-8) / 127
    q = (hidden / scales[..., None]).round().clamp(-127, 127).to(torch.int8)
    return q.reshape(len(x), x.shape[1] - 2), scales, features[:, -2:].clone()


def dequantize_features(q, scales, tail):
    layers = scales.shape[1]
    hidden = q.float().reshape(len(q), layers, q.shape[1] // layers) * scales[..., None]
    return torch.cat((hidden.reshape(len(q), q.shape[1]), tail.float()), 1).half()


class FeatureStore:
    """Row access to cached features: all float16 (schema 2), or float16 plus int8 rows (schema 3).

    store[index] returns float16 rows (int8 rows are dequantized); store[index, column]
    returns one column. BanditRouter casts rows to float32 itself.
    """

    def __init__(self, cache):
        self.fp16 = cache["features"]
        self.plain = "features_q" not in cache
        if self.plain:
            self.shape = tuple(self.fp16.shape)
        else:
            self.q, self.scales, self.tail = cache["features_q"], cache["feature_scales"], cache["features_tail"]
            self.quantized, self.slot = cache["row_quantized"], cache["row_slot"]
            self.shape = (len(self.quantized), self.q.shape[1] + 2)

    def __len__(self):
        return self.shape[0]

    def _index(self, key):
        if isinstance(key, slice):
            return torch.arange(len(self))[key]
        key = torch.as_tensor(key)
        return key.nonzero().squeeze(1) if key.dtype == torch.bool else key

    def _rows(self, index):
        if self.plain:
            return self.fp16[index]
        quantized, slot = self.quantized[index], self.slot[index]
        out = torch.empty(len(index), self.shape[1], dtype=torch.float16)
        plain = ~quantized
        if plain.any():
            out[plain] = self.fp16[slot[plain]]
        if quantized.any():
            s = slot[quantized]
            out[quantized] = dequantize_features(self.q[s], self.scales[s], self.tail[s])
        return out

    def __getitem__(self, key):
        if isinstance(key, tuple):
            index, column = key
            index = self._index(index)
            if self.plain:
                return self.fp16[index, column]
            if not len(index):
                return torch.empty(0, dtype=torch.float16)
            return torch.cat([self._rows(chunk)[:, column] for chunk in index.split(65536)])
        return self._rows(self._index(key))

    def split(self, size):
        for start in range(0, len(self), size):
            yield self._rows(torch.arange(start, min(start + size, len(self))))

    def raw(self, start, end):
        """One problem's stored rows: ('float16', rows) or ('int8', q, scales)."""
        if self.plain:
            return ("float16", self.fp16[start:end])
        quantized, slot = self.quantized[start:end], self.slot[start:end]
        if quantized.all() and len(slot):
            return ("int8", self.q[slot], self.scales[slot])
        if quantized.any():
            raise ValueError("A problem mixes float16 and int8 rows")
        return ("float16", self.fp16[slot])


ROW_INT_COLUMNS = ("reference_index", "position", "input_id", "target_id")


def rows_to_columns(rows, problem_index):
    """One problem's per-row dicts -> column tensors (history hashes as 32 raw bytes)."""
    n = len(rows)
    columns = {"problem": torch.full((n,), problem_index, dtype=torch.int32)}
    for name in ROW_INT_COLUMNS:
        columns[name] = torch.tensor([r[name] for r in rows], dtype=torch.int32)
    columns["imitation_depth"] = torch.tensor([r["imitation_depth"] for r in rows], dtype=torch.int8)
    hashes = b"".join(bytes.fromhex(r["history_sha256"]) for r in rows)
    columns["history_sha256"] = (torch.frombuffer(bytearray(hashes), dtype=torch.uint8).reshape(n, 32)
                                 if n else torch.empty(0, 32, dtype=torch.uint8))
    return columns


def row_table(cache):
    """Column view of a cache's rows: new caches store columns, old ones a list of dicts."""
    if "row_columns" in cache:
        return cache["row_columns"]
    number = {p["id"]: i for i, p in enumerate(cache["problems"])}
    parts = []
    for p in cache["problems"]:
        start, end = p.get("row_start"), p.get("row_end")
        parts.append(rows_to_columns(cache["rows"][start:end], number[p["id"]]))
    return {k: torch.cat([part[k] for part in parts]) for k in parts[0]} if parts else {}


def row_dicts(cache, start=0, end=None):
    """Rows as the original per-row dicts (for replay checks and tests)."""
    if "row_columns" not in cache:
        return cache["rows"][start:end]
    table, ids = cache["row_columns"], [p["id"] for p in cache["problems"]]
    end = len(table["problem"]) if end is None else end
    out = []
    for i in range(start, end):
        row = {"problem_id": ids[int(table["problem"][i])]}
        for name in ROW_INT_COLUMNS:
            row[name] = int(table[name][i])
        row["history_sha256"] = bytes(table["history_sha256"][i].tolist()).hex()
        row["imitation_depth"] = int(table["imitation_depth"][i])
        out.append(row)
    return out
