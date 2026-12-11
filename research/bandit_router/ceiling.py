"""Ceiling test: TaH+ 0.6B generation in which every token the decider sends to a second pass is sampled
from a stronger model's next-token distribution instead.

Question: if the second pass at the decider's tokens were as good as a 1.7B model, how much would the answers
improve? This bounds what any better second pass (LoRA, teacher, more passes) could gain at these tokens.

`CeilingEngine` is `TaHEngine` with a second, stronger model (e.g. TaH+ 1.7B) running in lockstep, inside the
same CUDA-graphed decode step:

* The 0.6B runs exactly as in the engine: first pass, decider, second pass with its LoRA, its own K/V. Only the
  sampled token at a depth-2 row changes: it is drawn (same sampling parameters and random stream) from the
  strong model's logits at that position instead of the 0.6B's pass 1 + pass 2 logits.
* The strong model runs its FIRST PASS ONLY (its own decider is switched off), on the same token sequence, with
  its own page-size-one K/V pool (stream 0 only). Every step it processes each row's current input token: at a
  depth-1 row it advances (new K/V slot), at a depth-2 row it recomputes the same position (K/V written to a
  trash slot) and those logits are the ones sampled from.
* Its K/V pool mirrors the 0.6B's: per request it holds one entry per position (the 0.6B holds one per pass), so
  it is sized to the 0.6B pool + one spare entry per batch row and never runs out first. The engine's KV
  budget is split between the two pools. Host swap is disabled; under memory pressure the engine restarts the
  newest request from its prompt (the engine's normal fallback; counted in `last_run['restarts']`).
* The first answer token is sampled after prefill from the 0.6B as usual, whatever its depth (one token per
  answer; it is the fixed "<think>" opening in these chat formats).

`last_run['ceiling']` reports, over depth-2 rows (includes the rare overlap ghost rows): their number, how often
the strong model's most likely token equals the 0.6B's after pass 1 and after pass 1 + 2, and how often the
second pass moves the 0.6B's top token onto the strong model's (`fixed`) or off it (`broken`).

`substitute=False` (observe mode) leaves generation exactly as in TaHEngine (tokens sampled from the 0.6B) and
only measures these agreements: how close a checkpoint's own second pass is to the strong model at the tokens
its own decider chooses, in free generation.

Requirements: same vocabulary, same RoPE (frequencies are shared) and same number of attention heads per KV
group as the engine model; compile=False. TaH+ 0.6B and 1.7B satisfy them (28 layers, 8 KV heads, head_dim
128, rope_theta 1e6). `tah/engine` is not modified; see `ceiling_eval.py` to run an evaluation protocol with it.
"""
import time

import torch

from tah.engine.attention import AttentionRow, DecodeBucket
from tah.engine.engine import StepBucket, TaHEngine
from tah.engine.kv_cache import KVCapacityError, SlotPool
from tah.engine.model import EagerTaHModel
from tah.engine.scheduler import HostSwapOverflow
from tah.engine.tensors import upload


class _PairedAttention(DecodeBucket):
    """The 0.6B decode attention of one bucket; prepare() also plans the strong model's rows of that step."""
    step = None

    def prepare(self, rows, query=None):
        super().prepare(rows, query)
        self.step.prepare_strong(rows)


class CeilingBucket(StepBucket):
    def __init__(self, engine, size):
        super().__init__(engine, size)
        heads = engine.model.config['num_attention_heads']
        self.attention = _PairedAttention(engine.pool, size, engine.pool.capacity, heads,
            workspace=engine.decode_workspace, static_plan=True, buffers=engine.attention_buffers)
        self.attention.step = self
        self.engine = engine
        self.strong_attention = DecodeBucket(engine.strong_pool, size, engine.strong_pool.capacity,
            engine.strong.config['num_attention_heads'], workspace=engine.decode_workspace,
            static_plan=True, buffers=engine.strong_attention_buffers)
        self.strong_plan = engine.strong_plan[:, :size]  # per row: host position p, slot at p, slot at p + 1
        self.ones = engine.strong_ones[:size]

    def prepare_strong(self, rows):
        """Host planning (outside capture): K/V slots of the strong model at p and p + 1 for every row."""
        engine, pool = self.engine, self.engine.strong_pool
        caches, entries = [], []
        for row in rows:
            key = row.request.request_id
            cache = engine.strong_caches.get(key)
            if cache is None:
                if not (isinstance(key, tuple) and key[0] == 'graph-warmup'):
                    raise KeyError(f'request {key!r} has no strong-model cache')
                cache = engine.strong_caches[key] = pool.create_request(key, context_limit=engine.context_limit + 2)
            # Positions are contiguous from 0, so a slot is found by position. Reserving p + 1 covers the
            # overlap scheduler's two possible next rows: (p, d + 1) recomputes p, (p + 1, 1) advances.
            entries += [(cache, 0, p) for p in range(cache.streams[0].size, row.position + 2)]
            caches.append(cache)
        pool.reserve(entries)
        slots = [c.streams[0].host_slots for c in caches]
        self.strong_plan.copy_(upload([r.position for r in rows] + [s[r.position] for r, s in zip(rows, slots)]
                                      + [s[r.position + 1] for r, s in zip(rows, slots)], engine.device).view(3, -1))
        self.strong_attention.prepare([AttentionRow(c, r.position, 1) for r, c in zip(rows, caches)],
                                      query=(self.positions, self.ones))

    def _run(self, engine, rotary):
        model, strong = engine.model, engine.strong
        output = model.forward_cached(self.embeddings, self.positions, self.depths,
                                      self.slots, engine.pool, self.attention, rotary=rotary)
        before = self.logits.argmax(-1)  # depth-2 rows: the 0.6B's top token after pass 1
        self.logits.add_(output.logits)  # BF16 cumulative additions
        keep, raw, probability = engine.decider(self.logits, self.depths, output.hidden_states,
                                               hidden_indices=engine.decider_indices)
        keep = keep & (self.depths < model.max_iter)
        probability = torch.where(self.depths < model.max_iter, probability, 0.)
        # Strong model, first pass, on each row's current input token at the same position.
        tokens = engine.tokens.index_select(0, self.rows)
        second = self.depths > 1
        position_a, slot_a, slot_b = self.strong_plan
        slots = torch.where(second, engine.strong_pool.trash_slot,
                            torch.where(self.positions == position_a, slot_a, slot_b))
        strong_logits = strong.forward_cached(strong.model.embed_tokens(tokens, False), self.positions, self.ones,
                                              slots, engine.strong_pool, self.strong_attention, rotary=rotary).logits
        strong_top = strong_logits.argmax(-1)
        after_agree, before_agree = second & (strong_top == self.logits.argmax(-1)), second & (strong_top == before)
        engine.ceiling_counts.add_(torch.stack((second.sum(), after_agree.sum(), before_agree.sum(),
                                                (after_agree & ~before_agree).sum(), (before_agree & ~after_agree).sum())))
        target = torch.where(second[:, None], strong_logits, self.logits) if engine.substitute else self.logits
        sampled = self.sampler.sample(target, self.params, self.rng, active=~keep)
        if model.max_iter > 1:
            values, indices = self.logits.topk(min(model.input_topk, self.logits.shape[-1]), dim=-1)
            soft = (values.softmax(-1)[..., None] * model.model.embed_tokens.weight[indices]).sum(-2).to(model.dtype)
            next_input = torch.where(keep[:, None], soft,
                model.model.embed_tokens(sampled.clamp_min(0), False))
        else:
            next_input = model.model.embed_tokens(sampled.clamp_min(0), False)
        engine.logits.index_copy_(0, self.rows, torch.where(keep[:, None], self.logits, 0.))
        engine.embeddings.index_copy_(0, self.rows, next_input)
        engine.counters.index_copy_(0, self.rows, self.rng.counters)
        engine.tokens.index_copy_(0, self.rows, torch.where(keep, tokens, sampled.clamp_min(0)))
        return torch.stack((keep.double(), sampled.double(), raw.double(), probability.double()), -1)


class CeilingEngine(TaHEngine):
    """TaHEngine whose second-pass tokens are sampled from `strong_path`'s first pass (see module docstring)."""

    def __init__(self, model_path, config_override=None, *, strong_path, substitute=True, device='cuda', **options):
        if options.get('compile'):
            raise ValueError('CeilingEngine requires compile=False')
        options['host_swap_bytes'] = 0  # the strong pool has no swap path; pressure restarts requests instead
        self.strong = EagerTaHModel.from_pretrained(str(strong_path), device=device).eval().requires_grad_(False)
        decider = self.strong.eval_iter_decider or self.strong.iter_decider
        if decider is not None:
            decider.threshold.data.fill_(2.)  # probabilities never exceed 2: strong prefill is first pass only
        self.strong_path, self.substitute = str(strong_path), bool(substitute)
        self._probe_pending = None
        self.strong_caches = {}
        super().__init__(model_path, config_override, device=device, **options)
        mine, theirs = self.model.config, self.strong.config
        for key in ('vocab_size', 'head_dim', 'rope_theta', 'rope_scaling', 'num_attention_heads', 'num_key_value_heads'):
            if mine.get(key) != theirs.get(key):
                raise ValueError(f'strong model differs in {key}: {theirs.get(key)!r} vs {mine.get(key)!r}')
        self.memory_budget['ceiling'] = dict(strong_model=self.strong_path, kv_capacity=self.pool.capacity,
                                             strong_kv_capacity=self.strong_pool.capacity)

    def _allocate_runtime(self, kv_capacity, host_swap_bytes, swap_chunk_entries):
        b = self.max_batch_size
        if self._probe_pending is None:
            self._probe_pending = self.cuda_graphs  # the first call is the graph-memory probe (capacity b)
        if self._probe_pending:
            self._probe_pending, own = False, kv_capacity
        else:
            # kv_capacity is the engine's budget in 0.6B entries; split it so that the strong pool holds
            # as many entries as the 0.6B pool plus one per row.
            cfg, s = self.model.config, self.strong.config
            own_bytes = 4 * cfg['num_hidden_layers'] * cfg['num_key_value_heads'] * cfg['head_dim'] + 44
            strong_bytes = 4 * s['num_hidden_layers'] * s['num_key_value_heads'] * s['head_dim'] + 44
            own = (kv_capacity * own_bytes - (b + 1) * strong_bytes) // (own_bytes + strong_bytes)
            if own < b:
                raise KVCapacityError('KV budget too small for both models; decrease max_batch_size')
        super()._allocate_runtime(own, host_swap_bytes, swap_chunk_entries)
        s, cap = self.strong.config, own + b + 1
        self.strong_pool = SlotPool(cap, s['num_hidden_layers'], s['num_key_value_heads'], s['head_dim'],
                                    self.strong.max_iter, device=self.device, trash_slot=True)

        def empty(*shape, dtype=torch.long):
            return torch.empty(*shape, device=self.device, dtype=dtype)
        self.strong_attention_buffers = {name: empty(cap, dtype=dtype) for name, dtype in
            [('source_slots', torch.int32), ('source_pos', torch.long), ('source_depth', torch.int32), ('indices', torch.int32)]}
        self.strong_attention_buffers.update({name: empty(b, dtype=dtype) for name, dtype in
            [('starts', torch.int32), ('lengths', torch.int32), ('query_pos', torch.long), ('query_depth', torch.int32), ('counts', torch.int32)]})
        self.strong_attention_buffers.update(indptr=empty(b + 1, dtype=torch.int32),
            output=empty(b, s['num_attention_heads'], s['head_dim'], dtype=self.strong.dtype),
            descriptors=empty(b, 3 * self.strong.max_iter + 4))
        self.tokens = torch.zeros(b, dtype=torch.long, device=self.device)
        self.strong_plan = torch.zeros(3, b, dtype=torch.long, device=self.device)
        self.strong_ones = torch.ones(b, dtype=torch.long, device=self.device)
        self.ceiling_counts = torch.zeros(5, dtype=torch.long, device=self.device)
        self.strong_caches = {}

    def _release_runtime(self):
        self.strong_pool = self.strong_attention_buffers = self.tokens = None
        self.strong_plan = self.strong_ones = self.ceiling_counts = None
        self.strong_caches = {}
        super()._release_runtime()

    def _bucket(self, size):
        if size not in self.buckets:
            self.buckets[size] = CeilingBucket(self, size)
        return self.buckets[size]

    def _release_strong(self, key):
        cache = self.strong_caches.pop(key, None)
        if cache is not None:
            self.strong_pool.release(cache)

    def _prefill(self, state):
        started = time.perf_counter()
        cache = self.strong_caches[state.index] = self.strong_pool.create_request(
            state.index, context_limit=self.context_limit + 2)
        for start in range(0, len(state.prompt), self.prefill_chunk_size):
            self.strong.forward_chunk(state.prompt[start:start + self.prefill_chunk_size], self.strong_pool, cache,
                                      start_position=start, workspace=self.prefill_workspace)
        state.prefill_seconds += time.perf_counter() - started
        reason = super()._prefill(state)
        if reason is None:
            self.tokens[state.row] = state.generated[-1]
        return reason

    def _finish(self, state, reason, results, callback):
        self._release_strong(state.index)
        super()._finish(state, reason, results, callback)

    def _restart(self, state, running, swapped, free_rows, restarted):
        self._release_strong(state.index)
        super()._restart(state, running, swapped, free_rows, restarted)

    def _swap_out(self, state, running, swapped, free_rows):
        raise HostSwapOverflow('CeilingEngine keeps no host swap')

    def generate(self, requests, sampling=None, on_result=None):
        for key in list(self.strong_caches):  # graph-capture warm-up caches
            self._release_strong(key)
        self.ceiling_counts.zero_()
        try:
            results = super().generate(requests, sampling, on_result)
        finally:
            for key in list(self.strong_caches):
                self._release_strong(key)
        assert self.strong_pool.free_slots == self.strong_pool.capacity
        rows, after, before, fixed, broken = self.ceiling_counts.tolist()
        n = max(rows, 1)
        self.last_run['ceiling'] = dict(strong_model=self.strong_path, substitute=self.substitute,
                                        second_pass_rows=rows, strong_sampled_rows=rows if self.substitute else 0,
                                        top1_agreement=after / n, top1_agreement_pass1=before / n,
                                        fixed=fixed / n, broken=broken / n)
        return results
