"""Teacher pass: a larger TaH checkpoint's next-token distribution over each reference token.

For every reference token of every problem, teacher-forces prompt + reference through the
teacher (native TaH decisions, engine `forward_chunk`) and stores the teacher's top-k token
ids and probabilities and its NLL of the reference token. Prompts and references are
tokenized with the *student's* tokenizer, exactly as collection does; the teacher must use
the same tokenizer (checked by file hash). Row i of a problem predicts reference token i,
the same row order as the collection shards.

One file per problem in OUTPUT/problems/, written atomically; finished problems are skipped,
so an interrupted run resumes with the same command.

  python -m research.bandit_router.teacher --references RUN/references.jsonl --output-dir RUN/teacher
"""
import argparse
import json
from pathlib import Path
import time

import torch

from .collect_large import atomic_save
from .core import digest
from .engine_run import encode_problem, model_hashes, write_json
from .run import load_references

TOKENIZER_FILES = ('tokenizer.json', 'vocab.json', 'merges.txt', 'tokenizer_config.json')


def teacher_rows(model, pool, prompt, reference, *, top_k, chunk):
    """Top-k ids/probabilities and reference NLL for each reference token: ([R, k], [R, k], [R])."""
    tokens = torch.tensor(prompt + reference, dtype=torch.long)
    first = len(prompt) - 1  # input position that predicts reference token 0
    request = pool.create_request(('teacher', digest(tokens.tolist())), context_limit=len(tokens))
    ids, probs, nll = [], [], []
    try:
        for start in range(0, len(tokens) - 1, chunk):
            end = min(start + chunk, len(tokens) - 1)  # the last token predicts nothing
            output = model.forward_chunk(tokens[start:end], pool, request, start_position=start)
            lo = max(first, start)
            if lo >= end:
                continue
            logp = output.logits[lo - start:end - start].float().log_softmax(-1)
            targets = tokens[lo + 1:end + 1].to(logp.device)
            top = logp.topk(top_k, dim=-1)
            ids.append(top.indices.to(torch.int32).cpu())
            probs.append(top.values.exp().half().cpu())
            nll.append((-logp.gather(-1, targets[:, None]).squeeze(-1)).cpu())
    finally:
        pool.release(request)
    ids, probs, nll = torch.cat(ids), torch.cat(probs), torch.cat(nll)
    if len(nll) != len(reference):
        raise AssertionError('teacher rows do not match reference tokens')
    return ids, probs, nll


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--references', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--teacher', default='models/TaH-plus-1.7B')
    p.add_argument('--student', default='models/TaH-plus-0.6B', help='tokenizer used by collection')
    p.add_argument('--max-reference-tokens', type=int, default=4096)
    p.add_argument('--top-k', type=int, default=20)
    p.add_argument('--chunk', type=int, default=512)
    p.add_argument('--imitation-threshold', type=float, default=0.9, help="teacher decider threshold (native)")
    p.add_argument('--max-problems', type=int, default=None, help='first N problems only (speed check)')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    from tah.engine.kv_cache import SlotPool
    from tah.engine.model import EagerTaHModel
    from transformers import AutoTokenizer

    teacher_hashes, student_hashes = model_hashes(args.teacher), model_hashes(args.student)
    differ = [f for f in TOKENIZER_FILES if teacher_hashes.get(f) != student_hashes.get(f)]
    if differ:
        raise ValueError(f'teacher and student tokenizers differ: {differ}')
    all_records = load_references(args.references)
    records = all_records[:args.max_problems]
    tokenizer = AutoTokenizer.from_pretrained(args.student)
    model = EagerTaHModel.from_pretrained(args.teacher, device=args.device).eval().requires_grad_(False)
    (model.eval_iter_decider or model.iter_decider).threshold.data.fill_(args.imitation_threshold)
    settings = dict(teacher=Path(args.teacher).name, teacher_sha256=teacher_hashes,
                    student_tokenizer=Path(args.student).name, top_k=args.top_k,
                    imitation_threshold=args.imitation_threshold, max_reference_tokens=args.max_reference_tokens,
                    reference_sha256=digest(all_records), row_order='reference token index')
    root = args.output_dir
    (root / 'problems').mkdir(parents=True, exist_ok=True)
    manifest = root / 'teacher.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError(f'{manifest} has different settings; use a new output directory')
    write_json(manifest, settings)

    cfg = model.config
    longest = 512 + args.max_reference_tokens
    pool = SlotPool(2 * longest, cfg['num_hidden_layers'], cfg['num_key_value_heads'], cfg['head_dim'],
                    model.max_iter, device=model.device, dtype=model.dtype)
    started, tokens_done, done = time.perf_counter(), 0, 0
    for record in records:
        path = root / 'problems' / f"{record['id']}.pt"
        if path.exists():
            continue
        prompt, reference = encode_problem(tokenizer, record, args.max_reference_tokens, cfg['max_position_embeddings'])
        with torch.inference_mode():
            ids, probs, nll = teacher_rows(model, pool, prompt, reference, top_k=args.top_k, chunk=args.chunk)
        atomic_save(dict(problem_id=record['id'], reference_tokens=len(reference), top_ids=ids, top_probs=probs,
                         reference_nll=nll, settings_sha256=digest(settings)), path)
        done += 1
        tokens_done += len(reference)
        elapsed = time.perf_counter() - started
        if done % 20 == 0 or done == len(records):
            print(json.dumps(dict(stage='teacher', done=done, tokens=tokens_done, seconds=round(elapsed, 1),
                                  tokens_per_second=round(tokens_done / elapsed, 1),
                                  mean_reference_nll=float(nll.mean()), top_k_mass=float(probs.float().sum(-1).mean()))),
                  flush=True)
    finished = sum((root / 'problems' / f"{r['id']}.pt").exists() for r in records)
    print(json.dumps(dict(stage='teacher_complete' if finished == len(records) else 'teacher_partial',
                          problems=finished, of=len(records))), flush=True)


if __name__ == '__main__':
    main()
