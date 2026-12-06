"""Collection v2: the batched paired step plus per-token extras and teacher-expected losses.

Same arithmetic as `BatchedEnginePairs` for the depth-1 and depth-2 passes, the imitation
decision, the reference-token losses and the stored hidden states (any layer set, 0 = the
embedding output), so v1 values are reproduced exactly. Computed in the same CUDA graph and
stored for **every** reference token (not only sampled rows):

- `token_scalars` [R, len(SCALARS)] float32, columns named in SCALARS;
- `token_topk_logits` [R, k] float16: the top-k depth-1 logit values (the checkpoint decider's
  logit input; bf16 values are exact in float16 at these magnitudes).

Teacher-expected losses use a teacher pass (`teacher.py`): for reference token i the teacher's
top-k ids and probabilities q (renormalized over its top k); the expected loss of action a is
-sum_k q_k log p_a(token_k). They average over plausible next tokens instead of the single
reference token, so they are a less noisy reward. See PLAN_FEATURES.md.
"""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .core import digest
from .engine_batch import BatchedEnginePairs, collect_batched

SCALARS = ('entropy_1', 'top1_prob_1', 'top2_prob_1', 'top3_prob_1', 'top4_prob_1', 'top5_prob_1',
           'decider_probability', 'decider_logit', 'entropy_2', 'top1_prob_2', 'kl_2_from_1', 'kl_1_from_2',
           'teacher_loss_1', 'teacher_loss_2', 'teacher_topk_mass')
DEFAULT_LAYERS = (0, 1, 7, 13, 14, 20, 26, 28)  # checkpoint decider's layers plus v1's shallow/middle/final
LOGIT_TOPK = 100


def load_teacher(teacher_dir, record_id):
    """Teacher top-k ids/probabilities of one problem: ([R, k] long, [R, k] float32); start() checks R."""
    saved = torch.load(Path(teacher_dir) / 'problems' / f'{record_id}.pt', map_location='cpu', weights_only=True)
    return saved['top_ids'].long(), saved['top_probs'].float()


class BatchedEnginePairsV2(BatchedEnginePairs):
    def __init__(self, model, batch_size, max_reference_tokens, *, teacher_topk, layers=DEFAULT_LAYERS, **kwargs):
        if any(not 0 <= layer <= model.config['num_hidden_layers'] for layer in layers):
            raise ValueError('feature layers must be hidden-state indices 0..num_hidden_layers')
        self.teacher_topk = teacher_topk
        super().__init__(model, batch_size, max_reference_tokens, layers=layers, **kwargs)

    def _allocate_extra(self):
        device, rows = self.model.device, self.max_reference_tokens + 1
        vocab = self.model.config['vocab_size']
        self.logit_topk = min(LOGIT_TOPK, vocab)
        self.scalars = torch.zeros(self.batch_size, rows, len(SCALARS), device=device)
        self.topk_logits = torch.zeros(self.batch_size, rows, self.logit_topk, device=device, dtype=torch.float16)
        # Per-lane teacher rows, indexed by the storage row inside the graph (no per-step host work).
        # Row max_reference_tokens (the idle discard row) stays zero.
        self.teacher_ids = torch.zeros(self.batch_size, rows, self.teacher_topk, device=device, dtype=torch.long)
        self.teacher_probs = torch.zeros(self.batch_size, rows, self.teacher_topk, device=device)

    def start(self, lane, request_id, prompt, context_limit, *, teacher):
        ids, probs = teacher
        n = context_limit - len(prompt)
        if ids.shape != (n, self.teacher_topk) or probs.shape != ids.shape:
            raise ValueError('teacher rows must be [reference tokens, teacher_topk]')
        prefill = super().start(lane, request_id, prompt, context_limit)
        self.teacher_ids[lane].zero_()
        self.teacher_probs[lane].zero_()
        self.teacher_ids[lane, :n] = ids.to(self.teacher_ids.device)
        self.teacher_probs[lane, :n] = probs.to(self.teacher_probs.device)
        return prefill

    def _compute(self):
        """`BatchedEnginePairs._compute` plus the per-token extras (same graph)."""
        model, pool = self.model, self.pool
        ids, target, pos, slots1, slots2, store = self.inputs
        embed = model.model.embed_tokens
        embedding = embed(ids, False)
        rotary = model.model.rotary_emb(embedding[None], pos, sequence_length=1)
        first = model.forward_cached(embedding, pos, self.depth_rows[0], slots1, pool, self.buckets[0],
                                     rotary=rotary)
        keep, raw, probability = self.decider(first.logits, 1, first.hidden_states, hidden_indices=self.decider_indices)
        logp1 = F.log_softmax(first.logits.float(), dim=-1)
        p1 = logp1.exp()
        entropy1 = -(p1 * logp1).sum(-1, keepdim=True)
        # v1 feature layout: selected hidden states, then entropy and max probability (as core.features).
        selected = first.hidden_states.index_select(-2, self.feature_indices)
        state = torch.cat((selected.flatten(-2).float(), entropy1, p1.max(-1, keepdim=True).values), -1)
        loss1 = F.cross_entropy(first.logits.float(), target, reduction='none')
        values, indices = first.logits.topk(min(model.input_topk, first.logits.shape[-1]), dim=-1)
        soft = (values.softmax(-1)[..., None] * embed.weight[indices]).sum(-2).to(model.dtype)
        second = model.forward_cached(soft, pos, self.depth_rows[1], slots2, pool, self.buckets[1],
                                      rotary=rotary)
        combined = (first.logits + second.logits).float()
        loss2 = F.cross_entropy(combined, target, reduction='none')
        losses = torch.stack((loss1, loss2), 1)
        self.features.index_put_((self.lane_index, store), state.half())
        self.losses.index_put_((self.lane_index, store), losses)

        logp2 = F.log_softmax(combined, dim=-1)
        p2 = logp2.exp()
        top5 = p1.topk(5, dim=-1).values
        teacher_ids = self.teacher_ids[self.lane_index, store]
        teacher_probs = self.teacher_probs[self.lane_index, store]
        mass = teacher_probs.sum(-1)
        q = teacher_probs / mass.clamp_min(1e-12)[:, None]
        scalars = torch.cat((
            entropy1, top5,
            probability.float()[:, None], raw.float()[:, None],
            -(p2 * logp2).sum(-1, keepdim=True), p2.max(-1, keepdim=True).values,
            (p2 * (logp2 - logp1)).sum(-1, keepdim=True), (p1 * (logp1 - logp2)).sum(-1, keepdim=True),
            -(q * logp1.gather(-1, teacher_ids)).sum(-1, keepdim=True),
            -(q * logp2.gather(-1, teacher_ids)).sum(-1, keepdim=True),
            mass[:, None]), -1)
        self.scalars.index_put_((self.lane_index, store), scalars)
        top_logits = first.logits.topk(self.logit_topk, dim=-1).values
        self.topk_logits.index_put_((self.lane_index, store), top_logits.half())
        return state, losses, keep

    def finish_extra(self, lane):
        """Shard keys with the lane's per-token extras (call before `finish`)."""
        rows = self.lanes[lane].rows
        return dict(token_scalars=self.scalars[lane, :rows].to('cpu', copy=True),
                    token_topk_logits=self.topk_logits[lane, :rows].to('cpu', copy=True))


def v2_settings(args):
    """Collection settings added by v2 (absent from v1 collections)."""
    teacher = json.loads((Path(args.teacher_dir) / 'teacher.json').read_text())
    config = json.loads((Path(args.model) / 'config.json').read_text())
    layers = list(args.feature_layers or DEFAULT_LAYERS)
    return dict(feature_layers=layers, token_scalars=list(SCALARS), token_topk_logits=min(LOGIT_TOPK, config['vocab_size']),
                teacher=dict(model=teacher['teacher'], top_k=teacher['top_k'], settings_sha256=digest(teacher)))


def collect_batched_v2(args, **kwargs):
    model, settings = kwargs['model'], kwargs['settings']

    def make_pairs(kv_slots):
        return BatchedEnginePairsV2(model, args.batch_size, args.max_reference_tokens, cuda_graphs=args.cuda_graphs,
                                    kv_slots=kv_slots, layers=settings['feature_layers'],
                                    teacher_topk=settings['teacher']['top_k'])

    def problem_inputs(record):
        return dict(teacher=load_teacher(args.teacher_dir, record['id']))

    return collect_batched(args, make_pairs=make_pairs, problem_inputs=problem_inputs, **kwargs)


def verify_batched_v2(model, meta, items, teacher_dir):
    """Replay saved v2 shards alone in lane 0 (other lanes idle): histories, all losses, kept
    features and every per-token extra must be bit-exact. items: (problem, shard) pairs."""
    longest = max(len(p['prompt_token_ids']) + len(p['reference_token_ids']) for p, _ in items)
    pairs = BatchedEnginePairsV2(model, meta['collection_batch_size'], meta['max_reference_tokens'],
                                 cuda_graphs=meta['collection_cuda_graphs'],
                                 kv_slots=2 * longest + 2 * meta['collection_batch_size'],
                                 layers=meta['feature_layers'], teacher_topk=meta['teacher']['top_k'])
    idle = [None] * (pairs.batch_size - 1)
    checked = 0
    try:
        for problem, shard in items:
            prompt, reference = problem['prompt_token_ids'], problem['reference_token_ids']
            tokens, first = prompt + reference, len(prompt) - 1
            teacher = load_teacher(teacher_dir, problem['id'])
            prefill = pairs.start(0, problem['id'], prompt, len(tokens), teacher=teacher)
            depths = [pairs.step([(tokens[p], tokens[p + 1], p)] + idle)[0] for p in range(first, len(tokens) - 1)]
            extra = pairs.finish_extra(0)
            features_all, losses_all = pairs.finish(0)
            assert prefill + depths == problem['imitation_history_depths'], 'imitation history differs'
            assert torch.equal(losses_all, problem['all_action_losses']), 'action losses differ'
            kept = [row['reference_index'] for row in shard['rows']]
            assert torch.equal(features_all[kept], shard['features']), 'features differ'
            assert torch.equal(extra['token_scalars'], shard['token_scalars']), 'token scalars differ'
            assert torch.equal(extra['token_topk_logits'], shard['token_topk_logits']), 'top-k logits differ'
            checked += len(reference)
    finally:
        pairs.release()
    return dict(verified_rows=checked, verified_problems=len(items), fixed_history_replay='passed',
                all_action_losses='bit_exact', features='bit_exact', token_extras='bit_exact',
                batch_size=pairs.batch_size, step_path=pairs.graph_info['path'], graph_error=pairs.graph_info['error'])
