"""Batched paired teacher forcing: B problems advance one reference token per step.

Same per-row arithmetic as `EnginePairs.step_device` (native decider, features,
losses, soft top-k depth-2 input, bf16 additive logits), computed for B lanes at
once on one persistent KV pool. Every step runs exactly B rows; idle lanes run a
fixed dummy row whose outputs are discarded, so a lane's results depend only on
its own problem. The only host synchronization per step is the B imitation
decisions; features and losses stay on the device until a problem ends.
"""
from collections import deque
from dataclasses import dataclass, field
import json
import time

import torch
from torch.nn import functional as F

from tah.engine.attention import AttentionRow, DecodeBucket
from tah.engine.kv_cache import SlotPool
from .core import digest, features, quantize_features

MAX_PROMPT_TOKENS = 512
HOST_SYNC = 'imitation_decisions_per_batched_step_features_per_problem'


@dataclass
class Lane:
    request: object
    reserved: int  # pool slots held for this problem: 2 x (prompt + reference)
    rows: int = 0  # stored reference rows (next storage index)


class BatchedEnginePairs:
    """B lanes of paired depth-1/depth-2 teacher forcing with frozen imitation history.

    Per step: reserve both streams' slots of every active lane (pre-allocating the
    depth-2 slot is invisible to the depth-1 query, which sees key_depth <= 1),
    prepare both decode buckets, run pass 1 and pass 2 for all rows, read the
    imitation decisions once, then pop the depth-2 slot of every lane that stops.
    """

    def __init__(self, model, batch_size, max_reference_tokens, *, max_prompt_tokens=MAX_PROMPT_TOKENS,
                 static_plan=True, cuda_graphs=False, kv_slots=None, layers=None):
        if model.max_iter != 2:
            raise ValueError('Bandit training requires a depth-2 checkpoint')
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if model.model.rotary_emb.kind in ('dynamic', 'longrope'):
            # Their frequencies depend on the longest position in the batch, which
            # would make a lane's result depend on its neighbours.
            raise ValueError('Batched collection requires position-independent RoPE frequencies')
        self.model, self.batch_size = model, batch_size
        self.max_prompt_tokens, self.max_reference_tokens = max_prompt_tokens, max_reference_tokens
        cfg = model.config
        n = cfg['num_hidden_layers']
        # layers: hidden-state indices stored as features (0 is the embedding output); default shallow/middle/final.
        self.layers = (1, max(1, n // 2), n) if layers is None else tuple(layers)
        device = model.device
        # A problem holds at most 2 x (prompt + reference) - 2 slots (stream 0 and the
        # depth-2 stream 1, each below its context length); start() reserves 2 x
        # (prompt + reference), so a running problem never runs out of slots. Default
        # pool: every lane at the worst case (prompt 512, reference at the cap), so
        # admission never waits. kv_slots: a smaller shared pool; admission then waits
        # until the next problem fits. Two permanent slots per lane hold the idle row.
        self.lane_capacity = 2 * (max_prompt_tokens + max_reference_tokens)
        capacity = batch_size * (self.lane_capacity + 2) if kv_slots is None else kv_slots
        if capacity <= 2 * batch_size:
            raise ValueError('KV pool too small for the idle rows')
        self.room, self.reserved = capacity - 2 * batch_size, 0
        self.pool = SlotPool(capacity, n, cfg['num_key_value_heads'], cfg['head_dim'], 2,
                             device=device, dtype=model.dtype)
        workspace = (torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
                     if device.type == 'cuda' else None)
        # One bucket per pass; passes run one after another, so they share the
        # float workspace but keep separate metadata (both are prepared up front).
        self.buckets = tuple(DecodeBucket(self.pool, batch_size, capacity, cfg['num_attention_heads'],
                                          workspace=workspace, static_plan=static_plan) for _ in range(2))
        self.decider = model.eval_iter_decider or model.iter_decider
        self.decider_indices = (torch.tensor(self.decider.selected_layers(n), device=device, dtype=torch.long)
                                if hasattr(self.decider, 'selected_layers') else None)
        self.feature_indices = torch.tensor(self.layers, device=device, dtype=torch.long)
        self.depth_rows = tuple(torch.full((batch_size,), d, device=device, dtype=torch.long) for d in (1, 2))
        self.lane_index = torch.arange(batch_size, device=device)
        self.feature_dim = len(self.layers) * cfg['hidden_size'] + 2
        # Row max_reference_tokens of each lane is the discard row for idle lanes.
        self.features = torch.zeros(batch_size, max_reference_tokens + 1, self.feature_dim,
                                    device=device, dtype=torch.float16)
        self.losses = torch.zeros(batch_size, max_reference_tokens + 1, 2, device=device)
        self.idle = []
        for lane in range(batch_size):
            request = self.pool.create_request(('idle', lane), context_limit=1)
            slots = self.pool.reserve([(request, 0, 0), (request, 1, 0)])
            self.idle.append((request, slots))
        self.lanes = [None] * batch_size
        # Fixed-address step inputs (rows of _stage's values), read by eager and graph steps.
        self.inputs = torch.zeros(6, batch_size, device=device, dtype=torch.long)
        self.graph, self.graph_outputs = None, None
        self.graph_info = dict(requested=cuda_graphs, path='eager', error=None)
        self.steps = dict(eager=0, graph=0)
        self._allocate_extra()
        if cuda_graphs:
            self.capture()

    def _allocate_extra(self):
        """Hook for subclasses: fixed-address buffers that `_compute` needs, allocated before capture."""

    def fits(self, context_limit):
        """Whether a problem of prompt + reference = context_limit tokens can be admitted now."""
        return self.reserved + 2 * context_limit <= self.room

    def start(self, lane, request_id, prompt, context_limit):
        """Admit a problem into an idle lane; eager prompt prefill as `EnginePairs.start`."""
        if self.lanes[lane] is not None:
            raise RuntimeError('Finish the lane\'s previous problem first')
        if not 1 <= len(prompt) <= self.max_prompt_tokens or \
                not 1 <= context_limit - len(prompt) <= self.max_reference_tokens:
            raise ValueError('Problem exceeds the lane capacity')
        if not self.fits(context_limit):
            raise RuntimeError('KV pool has no room for this problem; finish a running problem first')
        request = self.pool.create_request(('problem', request_id), context_limit=context_limit)
        self.reserved += 2 * context_limit
        self.lanes[lane] = Lane(request, 2 * context_limit)
        history = []
        for start in range(0, len(prompt) - 1, 128):
            output = self.model.forward_chunk(prompt[start:min(start + 128, len(prompt) - 1)],
                self.pool, request, start_position=start)
            history.extend(output.iter_count.tolist())
        return history

    def _stage(self, inputs):
        """Host part of a step: allocate, prepare both buckets, upload the step inputs.

        Everything here stays outside the CUDA graph; the upload is one asynchronous copy.
        """
        if len(inputs) != self.batch_size:
            raise ValueError('one input per lane required')
        if any(item is not None and self.lanes[lane] is None for lane, item in enumerate(inputs)):
            raise RuntimeError('input for a lane without a problem')
        entries = [(self.lanes[lane].request, stream, item[2])
                   for lane, item in enumerate(inputs) if item is not None for stream in (0, 1)]
        reserved = iter(self.pool.reserve(entries))
        values = [[], [], [], [], [], []]  # ids, targets, positions, depth-1 slots, depth-2 slots, storage rows
        rows = ([], [])
        for lane, item in enumerate(inputs):
            if item is None:
                request, slots = self.idle[lane]
                item, store = (0, 0, 0), self.max_reference_tokens
            else:
                request, store = self.lanes[lane].request, self.lanes[lane].rows
                slots = (next(reserved), next(reserved))
            for column, value in zip(values, (*item, *slots, store)):
                column.append(value)
            for depth in (1, 2):
                rows[depth - 1].append(AttentionRow(request, item[2], depth))
        # Allocation is finished: preparing now cannot be invalidated before both passes.
        for bucket, bucket_rows in zip(self.buckets, rows):
            bucket.prepare(bucket_rows)
        cuda = self.inputs.device.type == 'cuda'
        # Fresh pinned tensor per step: its allocator tracks the asynchronous copy.
        self.inputs.copy_(torch.tensor(values, dtype=torch.long, pin_memory=cuda), non_blocking=cuda)

    def _compute(self):
        """Device part of a step (both passes, features, losses, storage); captured as one graph."""
        model, pool = self.model, self.pool
        ids, target, pos, slots1, slots2, store = self.inputs
        embed = model.model.embed_tokens
        embedding = embed(ids, False)
        # Position-independent RoPE kinds only (checked in __init__): sequence_length is unused.
        rotary = model.model.rotary_emb(embedding[None], pos, sequence_length=1)
        first = model.forward_cached(embedding, pos, self.depth_rows[0], slots1, pool, self.buckets[0],
                                     rotary=rotary)
        keep, _, _ = self.decider(first.logits, 1, first.hidden_states, hidden_indices=self.decider_indices)
        state = features(first.logits, first.hidden_states, self.layers, indices=self.feature_indices)
        loss1 = F.cross_entropy(first.logits.float(), target, reduction='none')
        values, indices = first.logits.topk(min(model.input_topk, first.logits.shape[-1]), dim=-1)
        soft = (values.softmax(-1)[..., None] * embed.weight[indices]).sum(-2).to(model.dtype)
        second = model.forward_cached(soft, pos, self.depth_rows[1], slots2, pool, self.buckets[1],
                                      rotary=rotary)
        # Preserve the native bf16 additive-logit arithmetic.
        loss2 = F.cross_entropy((first.logits + second.logits).float(), target, reduction='none')
        losses = torch.stack((loss1, loss2), 1)
        # Idle lanes write to the discard row max_reference_tokens.
        self.features.index_put_((self.lane_index, store), state.half())
        self.losses.index_put_((self.lane_index, store), losses)
        return state, losses, keep

    @torch.inference_mode()
    def capture(self):
        """Capture `_compute` as one CUDA graph; on failure keep the eager path and record why."""
        device = self.model.device
        if device.type != 'cuda':
            self.graph_info.update(path='eager', error='CUDA graphs need a CUDA device')
            return
        started = time.perf_counter()
        stream = torch.cuda.Stream(device=device)
        try:
            self._stage([None] * self.batch_size)  # idle rows: valid slots and attention metadata
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(2):  # finish JIT and library initialization before capture
                    self._compute()
            stream.synchronize()
            before = torch.cuda.memory_reserved(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = self._compute()
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
        except Exception as error:  # noqa: BLE001 - any capture failure falls back to eager
            torch.cuda.synchronize(device)
            self.graph_info.update(path='eager', error=f'{type(error).__name__}: {error}')
            return
        self.graph, self.graph_outputs = graph, outputs
        self.graph_info.update(path='graph', error=None, capture_seconds=time.perf_counter() - started,
                               private_reserved_bytes=max(0, torch.cuda.memory_reserved(device) - before))

    @torch.inference_mode()
    def step_device(self, inputs):
        """inputs: per lane (token, target, position) or None for an idle lane.

        Stores each active lane's features/losses at its next row, and returns device
        tensors: features [B, D] (fp32), losses [B, 2], imitation keep [B] (bool).
        With a graph these are graph-owned and valid until the next step. Allocates both
        streams for every active lane; `step` pops the depth-2 slots of lanes that stop.
        """
        self._stage(inputs)
        if self.graph is not None:
            self.graph.replay()
            self.steps['graph'] += 1
            return self.graph_outputs
        self.steps['eager'] += 1
        return self._compute()

    @torch.inference_mode()
    def step(self, inputs):
        """One batched step; stores each active lane's row. Returns per-lane depth or None."""
        if any(item is not None and self.lanes[lane] is not None and self.lanes[lane].rows >= self.max_reference_tokens
               for lane, item in enumerate(inputs)):
            raise ValueError('reference longer than max_reference_tokens')
        _, _, keep = self.step_device(inputs)
        decisions = keep.tolist()  # the step's one host synchronization
        depths = []
        for lane, (item, continues) in enumerate(zip(inputs, decisions)):
            if item is None:
                depths.append(None)
                continue
            if not continues:
                self.pool.pop_last(self.lanes[lane].request, 1, item[2])
            self.lanes[lane].rows += 1
            depths.append(2 if continues else 1)
        return depths

    def finish(self, lane):
        """Copy the lane's stored rows to the host and free its problem."""
        state = self.lanes[lane]
        # copy=True: on a CPU device .cpu() would return a view of the reused buffer.
        features_all = self.features[lane, :state.rows].to('cpu', copy=True)
        losses_all = self.losses[lane, :state.rows].to('cpu', copy=True)
        self.pool.release(state.request)
        self.reserved -= state.reserved
        self.lanes[lane] = None
        return features_all, losses_all

    def release(self):
        for lane, state in enumerate(self.lanes):
            if state is not None:
                self.pool.release(state.request)
                self.reserved -= state.reserved
                self.lanes[lane] = None
        for request, _ in self.idle:
            self.pool.release(request)
        self.idle = []
        if self.graph is not None:
            self.graph.reset()
            self.graph, self.graph_outputs = None, None
        audit = self.pool.audit()
        assert audit['owned'] == 0 and audit['requests'] == 0
        return audit


@dataclass
class Problem:
    record: dict
    prompt: list
    reference: list
    prefill: list
    started: float
    depths: list = field(default_factory=list)

    def __post_init__(self):
        self.tokens = self.prompt + self.reference

    def next_input(self):
        p = len(self.prompt) - 1 + len(self.depths)
        return self.tokens[p], self.tokens[p + 1], p


def collect_batched(args, *, root, mine, settings, validation, model, tokenizer, device_name,
                    shard_k, shard_n, make_pairs=None, problem_inputs=None):
    """Lane scheduler for `engine_run collect --batch-size B`; shards as the batch-1 path.

    make_pairs(kv_slots): a BatchedEnginePairs subclass instead of the default; problem_inputs(record):
    extra keyword arguments for its start(); a `finish_extra(lane)` method adds shard keys.
    """
    from . import engine_run
    kv_slots = None
    if getattr(args, 'kv_pool_gb', None) is not None:
        cfg = model.config
        kv_slots = SlotPool.capacity_from_bytes(args.kv_pool_gb * 2**30, cfg['num_hidden_layers'],
                                                cfg['num_key_value_heads'], cfg['head_dim'], model.dtype)
    pairs = (BatchedEnginePairs(model, args.batch_size, args.max_reference_tokens, cuda_graphs=args.cuda_graphs,
                                kv_slots=kv_slots) if make_pairs is None else make_pairs(kv_slots))
    print(json.dumps(dict(stage='batched_step', batch_size=pairs.batch_size, kv_pool_slots=pairs.pool.capacity,
                          **pairs.graph_info)), flush=True)
    metadata = engine_run.engine_metadata(settings, pairs.layers, model)
    progress_path = engine_run.progress_path(root, shard_k, shard_n)
    started = time.perf_counter()
    total = done = tokens_this_run = tokens_computed = steps = 0
    pending = deque()
    for _, record in mine:
        rows = engine_run.finished_rows(engine_run.shard_path(root, record['id']), record, metadata)
        if rows is None:
            pending.append(record)
        else:
            total += rows
            done += 1
    active = [None] * pairs.batch_size
    head = None  # encoded (prompt, reference) of pending[0]
    with torch.inference_mode():
        try:
            while pending or any(p is not None for p in active):
                for lane in range(pairs.batch_size):
                    if active[lane] is None and pending:
                        record = pending[0]
                        if head is None:
                            head = engine_run.encode_problem(tokenizer, record, args.max_reference_tokens,
                                                             model.config['max_position_embeddings'])
                        prompt, reference = head
                        if not pairs.fits(len(prompt) + len(reference)):
                            if all(p is None for p in active):
                                raise ValueError(f'--kv-pool-gb is too small for problem {record["id"]}')
                            break  # keep the queue order: wait until a running problem finishes
                        pending.popleft()
                        head = None
                        problem_started = time.perf_counter()
                        prefill = pairs.start(lane, record['id'], prompt, len(prompt) + len(reference),
                                              **(problem_inputs(record) if problem_inputs else {}))
                        active[lane] = Problem(record, prompt, reference, prefill, problem_started)
                depths = pairs.step([None if p is None else p.next_input() for p in active])
                tokens_computed += sum(p is not None for p in active)
                steps += 1
                for lane, (problem, depth) in enumerate(zip(active, depths)):
                    if problem is None:
                        continue
                    problem.depths.append(depth)
                    if len(problem.depths) < len(problem.reference):
                        continue
                    shard_extra = pairs.finish_extra(lane) if hasattr(pairs, 'finish_extra') else {}
                    features_all, losses_all = pairs.finish(lane)
                    active[lane] = None
                    total += engine_run.save_problem(
                        engine_run.shard_path(root, problem.record['id']), problem.record, problem.prompt,
                        problem.reference, problem.prefill, problem.depths, features_all, losses_all,
                        settings, validation, metadata, device_name, problem.started,
                        extra=dict(step_path=pairs.graph_info['path'], **shard_extra))
                    done += 1
                    tokens_this_run += len(problem.reference)
                    elapsed = time.perf_counter() - started
                    # tokens_computed counts every lane-step, including problems still in flight.
                    engine_run.report_progress(progress_path, shard_k, shard_n, device_name, done, len(mine),
                                               total, tokens_this_run, elapsed, batch_size=pairs.batch_size,
                                               step_path=pairs.graph_info['path'], kv_pool_slots=pairs.pool.capacity,
                                               tokens_computed=tokens_computed,
                                               lane_occupancy=tokens_computed / (steps * pairs.batch_size),
                                               computed_tokens_per_second=tokens_computed / elapsed)
        finally:
            pairs.release()
    return done


def verify_batched(model, meta, items):
    """Replay each saved problem alone in lane 0 of the collection batch size (other lanes
    idle, same step path) and require exact equality of histories, all losses and the
    kept features at storage dtype. Lane independence makes this a full reproduction.
    """
    # One problem at a time: a pool for the longest one plus the idle rows.
    longest = max(len(p['prompt_token_ids']) + len(p['reference_token_ids']) for p, *_ in items)
    pairs = BatchedEnginePairs(model, meta['collection_batch_size'], meta['max_reference_tokens'],
                               cuda_graphs=meta['collection_cuda_graphs'],
                               kv_slots=2 * longest + 2 * meta['collection_batch_size'])
    idle = [None] * (pairs.batch_size - 1)
    checked = features_checked = 0
    try:
        for problem, stored, saved_losses, rows in items:
            prompt, reference = problem['prompt_token_ids'], problem['reference_token_ids']
            tokens, first = prompt + reference, len(prompt) - 1
            prefill = pairs.start(0, problem['id'], prompt, len(tokens))
            depths = [pairs.step([(tokens[p], tokens[p + 1], p)] + idle)[0] for p in range(first, len(tokens) - 1)]
            features_all, losses_all = pairs.finish(0)
            history = prefill + depths
            assert history == problem['imitation_history_depths'], 'imitation history differs'
            kept = [row['reference_index'] for row in rows]
            for row, index in zip(rows, kept):
                p = first + index
                assert row['history_sha256'] == digest(dict(tokens=tokens[:p], depths=history[:p]))
                assert row['imitation_depth'] == depths[index] and row['position'] == p
            all_losses = problem.get('all_action_losses')
            assert torch.equal(losses_all[kept], saved_losses), 'kept action losses differ'
            assert all_losses is None or torch.equal(losses_all, all_losses), 'action losses differ'
            if stored[0] == 'float16':
                assert torch.equal(features_all[kept], stored[1]), 'float16 features differ'
            else:
                q, scales, _ = quantize_features(features_all[kept], len(meta['hidden_layers']))
                assert torch.equal(q, stored[1]) and torch.equal(scales, stored[2]), 'int8 features differ'
            checked += len(reference)
            features_checked += len(kept)
    finally:
        pairs.release()
    return dict(verified_rows=checked, verified_feature_rows=features_checked, verified_problems=len(items),
                fixed_history_replay='passed', all_action_losses='bit_exact',
                features='bit_exact_at_storage_dtype', batch_size=pairs.batch_size,
                step_path=pairs.graph_info['path'], graph_error=pairs.graph_info['error'],
                note='Batched replay: each problem alone in lane 0 of the collection batch size, other lanes idle.')
