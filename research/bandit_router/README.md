# Frozen-TaH bandit router prototype

Implements the [CS475 proposal](https://docs.google.com/presentation/d/1_uOVU7VNYI1QoNVYafIdQDxy4w0s1bR42eR02nlC448/edit): freeze TaH+0.6B and its LoRA adapters, cache paired local rewards, train only a small routing MLP, and route output tokens at depth 1 or 2. Uses the original `tah/` model and its existing environment, not `tah2/`.

## Run on the CUDA machine

From `/root/TaH` with the existing `.venv-tah` environment:

```bash
.venv-tah/bin/python -m research.bandit_router.run collect \
  --references research/bandit_router/references.jsonl \
  --max-tokens 32 --output research/bandit_router/artifacts/cache.pt

OMP_NUM_THREADS=2 .venv-tah/bin/python -m research.bandit_router.run train \
  --cache research/bandit_router/artifacts/cache.pt \
  --penalty 0.05 --epochs 100 \
  --output research/bandit_router/artifacts/router.pt

.venv-tah/bin/python -m research.bandit_router.run generate \
  --router research/bandit_router/artifacts/router.pt \
  --prompt 'What is 17 + 25?' --max-tokens 32 \
  --output research/bandit_router/artifacts/generation.json
```

Collection refuses to overwrite an existing cache; choose a new output filename when rerunning. `--model` defaults to `models/TaH-plus-0.6B`, `--device` to `cuda:0`, and the frozen imitation threshold to `0.9`. Training can run on CPU with PyTorch and needs no model load. All three commands accept `--seed`. Run `--help` after a subcommand for options.

Generation supports `--policy stop`, `continue`, `imitation`, `entropy`, or `bandit` on the same checkpoint. Prompt prefill uses imitation for all policies; each policy then controls output-token decisions. Entropy and bandit thresholds default to those calibrated on validation. `--threshold` overrides them. Generation uses greedy decoding and records generated-token depths (including EOS if reached), total latent passes including prefill, continuation fraction, termination, and elapsed time excluding model loading.

## Fixed-history counterfactuals

Each reference problem is teacher-forced token by token:

1. Prefill the prompt except its final token with the frozen imitation router.
2. Clone the imitation KV cache twice, before processing the current input token.
3. Force the current token to STOP in one branch and CONTINUE in the other. Both see identical prior tokens and prior imitation depths.
4. Cache the depth-1 state and the next reference token's two cross-entropy losses. Assert bit-exact equality of depth-1 states and imitation decisions across branches.
5. Commit only the branch corresponding to the frozen imitation decision, then feed the next reference token.

The two branches call the native TaH wrapper, so CONTINUE uses its **additive depth-1 plus depth-2 logits**, with the trained input updater and depth-specific LoRA behavior intact. This is deliberately a slow, easily inspected collector: it reruns depth 1 and deep-copies full caches. It is suitable for a few problems; optimize only after verifying equivalence.

No target labels enter `model.forward`, avoiding the training helper that can force a token to continue. No counterfactual action can enter the next token's history. `core.py` contains the cache isolation, feature extraction, policy adapter, and objective; production model code is untouched.

## State, objective, and split

Features concatenate hidden states from transformer layers `(1, floor(N/2), N)`, next-token entropy, and maximum probability. HF index 0 is embeddings; layer 1 is the first transformer layer. For the 28-layer 0.6B checkpoint this gives `(1, 14, 28)` and 3,074 features. States depend only on the current prefix, not the reference target or its losses.

The router is a 64-unit SiLU MLP. Feature normalization uses **training problems only**. Optimize the exact full-information contextual-bandit objective:

```text
r(STOP)     = 0
r(CONTINUE) = loss_STOP - loss_CONTINUE - lambda
loss_router = -mean(sigmoid(router(state)) * r(CONTINUE))
```

Both rewards are observed offline, so action sampling and a REINFORCE estimator are unnecessary. Losses are stored without lambda, allowing a separate router to be trained for each penalty. Lambda must be nonnegative.

Split by normalized problem text using a fixed seed (90%/10% by default, at least one problem in each split). Duplicate question text stays in one split. Calibrate the hard routing threshold on validation to match its imitation continuation fraction; ties may prevent exact matching. The four synthetic reference problems are smoke-test data, not GSM8K/MATH500 test examples or a research training set. Two references are truncated by the 32-token pilot cap.

The report's always-1/2, entropy, imitation, bandit, and oracle rows are **local actions evaluated on the same fixed imitation histories**. They are not free-running policy benchmarks. The oracle uses the reference target and cannot be used at inference.

## Validation and saved pilot

```bash
.venv-tah/bin/python -m unittest research.bandit_router.test_core -v
.venv-tah/bin/python -m research.bandit_router.verify_cache \
  --cache research/bandit_router/artifacts/cache.pt
```

The CUDA pilot produced 114 paired rows across four problems. All 114 replayed against an unbranched imitation run with bit-exact depth-1 features and matching chosen-action losses. Five unit tests cover cache isolation, imitation-only history commits, reward-gradient direction, feature statistics, and duplicate-safe splitting.

With lambda `0.05`, training used 90 rows from three problems and validation used 24 rows from the remaining problem. The minimized training objective changed from `0.6853` to `-0.6671`. At the same validation average depth `1.0417`, local reference-token NLL was `2.5774` for imitation and `2.6865` for the bandit router. **This pilot does not demonstrate an improvement.** A 16-token bandit generation smoke test reached its token limit at average depth 1.0; it did not produce a complete answer.

Artifacts include `cache.pt`, `cache.verification.json`, `router.pt`, `router.report.json`, and `generation.json`. The cache records exact prompt/reference token IDs, per-token imitation depths, history hashes, selected layer indices, source hashes, and runtime. The router checkpoint includes normalization statistics, policy weights, lambda, threshold, and split/report metadata.

## Larger training experiment

The 200-problem experiment has completed. See [the audited results](RESULTS_MATH200.md): the selected epoch-10 checkpoint reduces local validation token loss by 0.53% relative to imitation at the same continuation rate. Both generation checks truncated; answer-accuracy gains remain untested.

`experiment.py` runs preparation, resumable collection, history replay checks, a five-penalty training sweep, and two generation smoke tests in order. Launch from `/root/TaH`:

```bash
nohup env OMP_NUM_THREADS=4 .venv-tah/bin/python -u \
  -m research.bandit_router.experiment \
  --output-dir research/bandit_router/math200 \
  --count 200 --max-reference-tokens 1024 \
  > research/bandit_router/math200.log 2>&1 < /dev/null &
```

Check progress with:

```bash
tail -f research/bandit_router/math200.log
cat research/bandit_router/math200/status.json
cat research/bandit_router/math200/progress.json
```

The process keeps running after disconnection. A file lock prevents two copies of this experiment from running concurrently. Rerun the same command to resume saved complete-problem shards after a failure. Completed penalties also resume without retraining. Existing toy results are preserved. If settings or collector code change, use a new directory.

Preparation pins the public `open-r1/Mixture-of-Thoughts` math/train revision and uses seed 42. It deduplicates normalized questions and screens against the saved GSM8K/MATH500 test questions using normalized exact matches and five-word-shingle similarity. This is a practical lexical screen, not a guarantee against semantic overlap or contamination in the pretrained checkpoint. Only complete solutions of at most 1,024 tokens with a final response after `</think>` are selected; nothing is truncated. The length filter makes this a pilot of shorter MoT traces.

Collection shares depth 1 between actions, captures its STOP logits and KV snapshot before depth 2, and still commits only the imitation action. `verify_fast.py` checks this optimization against the original two-forward collector. The verified 24-token fixture matched both losses, states, and committed KV tensors bit-for-bit. Shards store features in float16 and losses in float32; a replay check verifies the first three complete problems at that storage precision.

Training splits 180/20 problems, normalizes from training only, and uses mini-batches, AdamW weight decay, gradient clipping, and early stopping. For each lambda in `[0, 0.01, 0.05, 0.1, 0.2]`, it evaluates every epoch and saves the checkpoint with the best **hard-policy validation token loss at imitation's continuation budget**. It then reports continuation budgets from 0% to 100%. Raw policy logits determine calibration and inference decisions, avoiding loss of ranking when sigmoid probabilities round to 1. The best penalty is selected by validation NLL at the same imitation budget.

`math200/training/` contains per-epoch curves, per-penalty checkpoints/reports, `selected_router.pt`, and `summary.json`. Validation is used for model and threshold selection, so these measurements are tuning diagnostics. They require a separate test evaluation before making an accuracy claim. The final two generation checks use 512-token caps on one arithmetic prompt; completed answers and truncations remain visible in their JSON files.

For the next experiment, supply JSONL rows with `id`, `question`, and a complete `reference` assistant continuation. Screen/deduplicate training problems against benchmark test questions before collection. Train on a meaningful math set, tune lambda and thresholds on validation, then generate completed GSM8K/MATH500 answers under all five policies at matched compute budgets. Final-answer accuracy requires that separate generation evaluation.

## Engine-backed training experiment

The reference path remains available. Use `--backend engine` to collect paired
STOP/CONTINUE losses with the new engine's persistent KV cache, verify frozen
imitation histories, train the existing five-penalty sweep, and run imitation
and bandit generation checks with CUDA graphs. Both use the same frozen 0.6B
checkpoint. A new directory keeps earlier caches and results intact.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-tah/bin/python -u -m research.bandit_router.experiment \
  --backend engine --model models/TaH-plus-0.6B --seed 42 \
  --count 500 --max-reference-tokens 1024 \
  --output-dir research/bandit_router/math500_engine_20261110
```

This is an exploratory training run, not an R1/R2 confirmatory evaluation.
Selection screens GSM8K/MATH500 overlap and preserves complete solutions; the
short-solution length bias remains. Expected split: 450 training and 50
validation problems. Training uses seed 42, width 64, AdamW learning rate
0.0003, weight decay 0.001, batch size 512, at most 100 epochs and patience 15.
Penalties are 0, 0.01, 0.05, 0.1 and 0.2; select minimum validation token loss
at imitation's continuation budget. These are tuning metrics, not test accuracy.

`experiment.json`, `collection.json`, `progress.json` and `status.json` record
settings and progress. Collection records engine source and checkpoint hashes
and rejects incompatible shards. The first three full histories are replayed
without counterfactual branching before training. Output schemas match the
existing sweep and audit tools. Generation applies the selected policy during
prefill too, unlike the legacy reference smoke script.

The [November 10 engine experiment record](ENGINE_EXPERIMENT_20261110.md) lists
the source snapshot, launch command, checks and saved engineering outputs.

## Batched collection

`engine_run collect` can run several problems at once in one process:
`--batch-size B` keeps B problems in flight (lanes), `--cuda-graphs` replays the
whole paired step as one CUDA graph, and `--kv-pool-gb G` lets the lanes share
one KV pool of G GiB instead of each reserving room for the longest possible
problem. Each lane's results depend only on its own problem; they differ from
batch-1 results only by bf16 rounding, so one collection must use one batch size
(`collection.json` enforces it). `verify` replays batched collections through the
same step and checks them bit for bit. Design, checks and measured speed:
[PLAN_BATCHING.md](PLAN_BATCHING.md); recommended options for the 10K run:
[vm2/README.md](vm2/README.md).

## Collection v2, packed data and streaming training

Plan and reasons: [PLAN_FEATURES.md](PLAN_FEATURES.md). The pipeline, in order:

1. `teacher.py --references R --output-dir T`: the TaH-plus-1.7B teacher's top-20 next
   tokens and probabilities for every reference token (same tokenizer, checked).
2. `engine_run collect ... --batch-size 32 --cuda-graphs --teacher-dir T`
   (`engine_batch_v2.py`): the batched collection, plus hidden layers 0,1,7,13,14,20,26,28
   per sampled row and, for every token, the top-100 depth-1 logits and the scalars in
   `engine_batch_v2.SCALARS` (first- and second-pass statistics, the checkpoint decider's
   output, teacher-expected losses of both actions). v1 values are unchanged; no cache.pt.
   `engine_run verify --run-dir D --references R --teacher-dir T` replays it bit for bit.
3. `pack_v2.py --run-dir D --references R --output-dir P [--split none]`: one raw column
   file per field (memory-mapped), train rows in one seeded random order (external
   bucket shuffle; RAM about two buckets).
4. `train_v2.py --data P --output-dir O`: streams the train rows from disk in blocks.
   `--inputs v1|decider|all|scalars` (`data_v2.PRESETS`; only values known before the
   second pass can be inputs), `--reward reference|teacher`, `--router bandit|decider`,
   `--init decider` (start from the checkpoint decider's weights; the run logs how far
   the float32 copy is from the stored bf16 decisions). Selection always uses the
   reference-token NLL; reports add teacher-expected NLL and two ceilings (reference
   oracle, teacher oracle).
5. `evaluate_v2.py --data P_heldout --training-dirs O... --output F`: as
   `evaluate_test.py`, with teacher-expected NLL, both oracles and all-token ceilings.

Tests: `test_collection_v2.py`, `test_train_v2.py` (tiny CPU model; the decider-shaped
router is checked against the engine's `MLPIterDecider` when the checkpoint is present).

## Export, matched-rate calibration and benchmarks

A decider-shaped router (`train_v2.py --router decider`) runs in generation as the
checkpoint's own decider, with no new engine code:

1. `export_decider.py --router CKPT --data P --held-out P_heldout --output-dir M`: a TaH
   checkpoint directory (links to the base files, new `iter_decider.bin`, new threshold in
   `tah_config.json`). The threshold is set on a bfloat16 replica of the decider (as the
   engine computes it) to imitation's continuation rate on the validation rows;
   `export.json` records rates, NLL and bf16-vs-float32 agreement.
2. `parity_engine.py subset|compare`: runs (`engine_run collect --model M`) a few held-out
   problems through the engine and compares its decisions with the offline router and the
   bf16 replica, token by token.
3. `calibrate_generation.py --router-model M --router-config Y [--base-config B]`:
   teacher-forced rates do not hold in free generation, so this generates answers to held-out
   MoT questions with both checkpoints (eval recipe's chat template and sampling) and bisects
   the router's bf16 threshold until its share of two-pass tokens matches the decider's.
4. Benchmarks: `eval/paper085/` (decider threshold 0.85, as in the authors' published 0.6B
   eval configs; one protocol per benchmark so decider and router results arrive pairwise),
   run with `script/tah/evaluation/run_protocol.py run` + `merge`.
5. Fixed-depth baselines: `eval/fixed_depth/` (the checkpoint with every token at depth 1, threshold 1.0, or
   at depth 2, threshold -1.0; same protocols, seed 42).
6. `second_pass_analysis.py --data P_heldout --router CKPT --output J`: per-token effect of a second pass on
   a packed held-out set (how often it helps, mean gain, top-1 right -> wrong and wrong -> right) for every
   token, the decider's tokens, entropy deciles, and the decider, router, entropy rule and teacher oracle at
   the decider's share. CPU, under a minute.
7. On-policy distillation (`onpolicy/`): the router answers training questions itself, the teacher
   and collection run on those answers with the router as the decision history, and the router is
   retrained from its own weights; `onpolicy/eval_vm2.sh` benchmarks a committed checkpoint on a second
   machine.
8. `rl_router.py pool|train|export`: sequence-level RL of the router on answer correctness. `pool` keeps
   on-policy problems the router answered within the token cap, with the gold answer (the MoT
   reference's final `\boxed{}`); `train` samples K rollouts per problem with a stochastic router
   (hashed logistic noise in a `decider_factory` wrapper, same token-sampling seed within a group),
   grades them with the benchmarks' MATH500 grader, and takes a REINFORCE step with group-normalised
   advantages on the router's decisions, replayed with `EagerTaHModel.forward(iter_count_labels=...)`;
   `export` writes a TaH checkpoint (then `calibrate_generation.py` and benchmarks as above).
9. Alternating round (second-pass LoRA retrained for the router's tokens, then the router for the new LoRA):
   `lora_second_pass.py data [--finished-only]|train|export` (the adapter, distilled toward a teacher's
   top-k on the positions the decision history sends to a second pass; `--finished-only` drops answers
   cut at the token cap), `lora_rewards.py` (recomputes a packed collection's reward columns under the new
   adapter), then `train_v2`, `export_decider.py` and calibration as above. Teachers: `teacher.py` (a TaH
   checkpoint through the engine), `teacher_hf.py` (a plain Hugging Face model with the same vocabulary,
   e.g. Qwen3-8B), `teacher_restyle.py` (one teacher's ordinary-token probabilities with another's on
   discourse markers such as "Wait"/"So"); `redecide.py` recomputes a data file's decision history with
   another decider.
10. Ceiling test: `ceiling.py` (`CeilingEngine`, a `TaHEngine` subclass) samples every token the decider
   sends to a second pass from a stronger model's first pass (e.g. TaH+ 1.7B, run in lockstep in the same
   CUDA graph with its own KV pool); all other tokens and the 0.6B's own passes are unchanged.
   `ceiling_eval.py --strong M run ...` runs a `run_protocol.py` protocol with it (then `run_protocol.py
   merge`); `ceiling_check.py` checks it on a few questions with greedy decoding.
   `--observe` keeps generation unchanged and only counts how often the second pass agrees with the
   stronger model's top token.
11. Second-pass LoRA, capacity and speed: `lora_fast.py train` is
   `lora_second_pass.py train` (same objective, data and output files; plus `--loss top1`,
   `--train-problems`, `--eval-train`; measures and saves after epochs 1, 2, every `--eval-every` (5) and the
   last) run faster: teacher targets read once into RAM, problems packed into
   16k-token sequences (flash attention per problem in the first pass, the second pass attends only within
   its own problem), the next pack prepared on the CPU while the GPU works, no host syncs in the loop.
   Capacity test: `--train-problems 200 --eval-train --loss top1 --epochs 30` (top-1 agreement on the training
   problems and on validation, i.e. whether the adapter can represent the teacher's choice at all).
   `lora_fast.py parity` compares it with `lora_second_pass.two_pass` on a few problems: adapter gradients
   must agree (cosine > 0.9999) and top-token flips stay at the bfloat16 level (old and new paths agree with
   an fp32 run equally often, ~96% after the first pass, ~91% after both).

Results: [report chapter 3](../../report/3-bandit-router/README.md) (items 1-6: router, export, calibration, benchmarks, fixed depth, per-token analysis; section 8: twelve-seed GSM8K comparison) and [report chapter 4](../../report/4-second-pass/README.md) (items 7-11: on-policy round, RL, alternating rounds, ceiling and agreement tests, capacity).
