"""Teacher pass with a plain Hugging Face causal LM (e.g. Qwen3-8B) instead of a TaH checkpoint.

Same output as `teacher.py` (OUTPUT/teacher.json and one OUTPUT/problems/ID.pt per problem with top_ids [R, k],
top_probs [R, k], reference_nll [R]), so every consumer (`lora_second_pass.py`, `lora_rewards.py`, collection
teacher columns) can use it unchanged. Prompts and references are tokenized with the *student's* tokenizer,
exactly as collection does; the teacher must have the same vocabulary (checked: token -> id maps of both
tokenizers, added tokens included, must be identical). Row i of a problem predicts reference token i.

The teacher reads prompt + reference in one forward pass (`use_cache=False`, scaled-dot-product attention) and
the output layer is applied in chunks of `--chunk` positions, so the [tokens, vocabulary] logits never exist at once.

One file per problem, written atomically; finished problems are skipped, so an interrupted run resumes with the
same command.

  python -m research.bandit_router.teacher_hf --references RUN/references.jsonl --teacher models/Qwen3-8B \
      --output-dir RUN/teacher_qwen3_8b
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


def teacher_rows(model, prompt, reference, *, top_k, chunk):
    """Top-k ids/probabilities and reference NLL for each reference token: ([R, k], [R, k], [R])."""
    device = model.device
    tokens = torch.tensor(prompt + reference, dtype=torch.long, device=device)
    first = len(prompt) - 1  # input position that predicts reference token 0
    hidden = model.model(input_ids=tokens[None, :-1], use_cache=False).last_hidden_state[0]
    targets = tokens[first + 1:]
    ids, probs, nll = [], [], []
    for start in range(first, len(tokens) - 1, chunk):
        end = min(start + chunk, len(tokens) - 1)
        logp = model.lm_head(hidden[start:end]).float().log_softmax(-1)
        top = logp.topk(top_k, dim=-1)
        ids.append(top.indices.to(torch.int32).cpu())
        probs.append(top.values.exp().half().cpu())
        nll.append((-logp.gather(-1, targets[start - first:end - first, None]).squeeze(-1)).cpu())
    ids, probs, nll = torch.cat(ids), torch.cat(probs), torch.cat(nll)
    if len(nll) != len(reference):
        raise AssertionError('teacher rows do not match reference tokens')
    return ids, probs, nll


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--references', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--teacher', type=Path, required=True, help='Hugging Face checkpoint directory')
    p.add_argument('--student', default='models/TaH-plus-0.6B', help='tokenizer used by collection')
    p.add_argument('--max-reference-tokens', type=int, default=4096)
    p.add_argument('--top-k', type=int, default=20)
    p.add_argument('--chunk', type=int, default=1024)
    p.add_argument('--max-problems', type=int, default=None, help='first N problems only (speed check)')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.student)
    teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError('teacher and student vocabularies differ')
    all_records = load_references(args.references)
    records = all_records[:args.max_problems]
    model = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    model = model.to(args.device).eval().requires_grad_(False)
    settings = dict(teacher=args.teacher.name, teacher_sha256=model_hashes(args.teacher), teacher_kind='huggingface',
                    student_tokenizer=Path(args.student).name, top_k=args.top_k,
                    max_reference_tokens=args.max_reference_tokens, reference_sha256=digest(all_records),
                    row_order='reference token index')
    root = args.output_dir
    (root / 'problems').mkdir(parents=True, exist_ok=True)
    manifest = root / 'teacher.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError(f'{manifest} has different settings; use a new output directory')
    write_json(manifest, settings)

    max_context = model.config.max_position_embeddings
    started, tokens_done, done = time.perf_counter(), 0, 0
    for record in records:
        path = root / 'problems' / f"{record['id']}.pt"
        if path.exists():
            continue
        prompt, reference = encode_problem(tokenizer, record, args.max_reference_tokens, max_context)
        with torch.inference_mode():
            ids, probs, nll = teacher_rows(model, prompt, reference, top_k=args.top_k, chunk=args.chunk)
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
