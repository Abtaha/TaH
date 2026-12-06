# Plan: richer router inputs and a less noisy training signal

Written December 3, 2026, after the 10K run (`math10k_engine_20261202`, cap 4096) and its held-out check. Branch: `bandit-10k`. Prefer additive changes; do not edit `tah/engine/`; defaults must reproduce earlier collections and runs.

## Why

On the 10K validation set (636K tokens), at the checkpoint decider's own budget (2.03% of tokens get a second pass):

| Router | Token NLL |
| --- | ---: |
| always 1 pass | 0.6752 |
| entropy rule | 0.6705 |
| checkpoint decider ("imitation") | 0.6670 |
| bandit (selected, lambda 0.2) | 0.6658 |
| oracle: the 2.03% of tokens with the largest loss reduction | 0.5214 |

(`evaluate_test.py --split validation`; the oracle sees the reference token, so part of its gain is noise no router can predict.)

Three observations drive this plan:

1. **Large local headroom, little captured.** The decider and the bandit capture about 5-6% of the oracle's gain over always-1. More data did not help: 200 → 500 → 10K problems gave 0.53% → 0.30% → 0.18% relative gain over imitation, and training saturates within a few epochs.
2. **The reward is one sample.** Each row's reward is the loss difference on the single reference next token. When the second pass moves probability to another plausible token, the reward is strongly negative although nothing went wrong. This is noise in the label, and it also inflates the oracle.
3. **The bandit sees less than the decider it competes with.** The checkpoint decider (`MLPIterDecider`, `tah_config.json`) reads hidden states of layers 0, 7, 13, 20, 26 plus the top-100 depth-1 logits, through a 6-block residual MLP of width 256. The bandit reads layers 1, 14, 28 plus entropy and max probability, through one hidden layer of width 64.

## What changes

### A. Router size sweep (running separately)

`vm2/router_sweep.sh` on the existing cache: width {128, 512} x depth {1, 2, 4, 8} x lambda {0, 0.2}, selection on validation only. Tells whether capacity alone matters with the current inputs.

### B1. Teacher pass (new module `teacher.py`)

`TaH-plus-1.7B` (same tokenizer as 0.6B: `tokenizer.json` and `vocab.json` hashes identical; check this in code) teacher-forced over prompt + reference through the engine's `forward_chunk`. For every reference token store the teacher's top-20 token ids (int32) and probabilities (float16), and the teacher's NLL of the reference token. One file per problem, resumable, like collection shards.

Estimated size: 28.2M reference tokens (10K + test) x 20 x 6 bytes ≈ 3.4 GB. Time: to be measured on 20 problems first (prefill-only, expected well under the collection time).

### B2. Collection v2 (opt-in options of `engine_run collect`; defaults unchanged)

Per **every** reference token (small; stored like `action_losses`):

- teacher-expected losses of both actions: `-sum_k q_k log p_a(k)` over the teacher's top-20 (renormalized), for a = stop, continue. This is the less noisy reward: it averages over plausible next tokens instead of one.
- `KL(p_continue || p_stop)` and `KL(p_stop || p_continue)`: how much the second pass changes the prediction, independent of the reference token.
- entropy, max probability, top-1 minus top-2 probability, top-5 probabilities of the depth-1 distribution;
- the checkpoint decider's probability and raw logit (already computed in the step).

Per **sampled** row (as today, `--keep-rate`):

- hidden states of layers {0, 1, 7, 13, 14, 20, 26, 28} (union of the decider's and the current bandit's layers; index 0 is the embedding output);
- the top-100 depth-1 logits (the decider's other input).

Storage: 8 x 1024 + 100 values x 2 bytes ≈ 16.6 KB per row; 3.5M rows ≈ 58 GB (the Windows partition has ~718 GB free). On the GPU the per-lane row buffer grows from 0.8 GB to about 2.2 GB, so the KV pool shrinks from 20 to about 18.5 GiB; measure the speed change before the full run.

`merge` writes each layer (and the logits block) as its own file, so training can load any subset without reading the rest. Peak RAM of merge must stay near one block, not the whole cache. Training rows are written **in one fixed random order** (seeded), so training can stream them from disk: see B3.

### B3. Training v2

- Loader: choose layers, logits block and per-token scalars; optional context window of per-token scalars from the previous positions (all tokens are stored, so this needs no new collection).
- Streaming from disk instead of loading the cache into RAM: the per-layer files are memory-mapped; each epoch reads the (already randomly ordered) training rows sequentially in large blocks, in a new random block order, shuffling rows within a block. Sequential NVMe reads (2-3 GB/s) make an epoch over 37-58 GB comparable to today's ~17 s compute per epoch. Validation rows (~640K) stay in RAM. Several trainings can then run at once and share the page cache.
- Targets: one-sample reward (as today) or teacher-expected reward; evaluate both on the one-sample NLL (the reported metric) and on the teacher-expected NLL.
- **Warm start from the checkpoint decider**: a router with the decider's architecture and inputs, initialized from its weights (at its own threshold it reproduces imitation's decisions on the stored rows; check this), then trained with the bandit objective. Starting from imitation, it can only be selected if it beats imitation on validation.
- Selection on validation only; the held-out test set is evaluated once per final candidate, and every candidate evaluated is reported.

### B4. Evaluation

`evaluate_test.py` extended with the teacher-expected oracle (a more realistic ceiling) and the new routers. The held-out test set is recollected with the same v2 options (1,000 problems, ~1 h).

## Status (2026-12-03)

- B1 teacher (`teacher.py`), B2 collection v2 (`engine_batch_v2.py`), packing (`pack_v2.py`),
  B3 training (`data_v2.py`, `router_v2.py`, `train_v2.py`) and B4 evaluation (`evaluate_v2.py`)
  are implemented; CPU tests pass (`test_collection_v2.py`, `test_train_v2.py`).
- GPU check, 8 held-out problems: v2 histories, all-token losses and shared layers are
  bit-identical to v1; `verify` replays v2 bit-exactly, including every new per-token value.
- Warm start on the same data: the float32 decider-shaped router differs from the stored
  bf16 decider logits by 0.0096 on average (max 0.041) and flips 0.13% of decisions.
- Not done: generation with a v2 router (computing v2 inputs while generating).

## Validation

- Defaults reproduce earlier `collection.json`, shards and training configs byte for byte (CPU tests, as for batching).
- History replay of v2 shards: bit-exact losses, decisions and every new per-token field at storage dtype, on the GPU that collected them (`verify --cache`).
- Teacher: tokenizer identity; teacher NLL of the references below the student's; top-20 mass reported.
- Warm-start router reproduces the decider's decisions on stored rows (exact up to bf16 vs float32 rounding; report the disagreement rate).

## Cost

| Step | GPU | Disk |
| --- | ---: | ---: |
| Teacher pass, 11K problems | to measure (expected 1-2 h) | ~3.4 GB |
| Collection v2, 10K + 1K test | ~10-11 h | ~65 GB |
| Training and evaluation | CPU | small |

## Open decisions

1. Layer set: the union above, or every 4th layer.
2. Training keep rate for v2: 1/8 as now (~58 GB of rows) or more; with streaming (B3) RAM no longer limits it, only disk and collection speed.
3. Order: run the teacher pass while v2 is being implemented, then the full v2 collection overnight.

## After the overnight run (agreed 2026-12-03)

Automatic: `vm2/run_v2.sh` via the schedule (10K v2 collection, pack, 5 trainings + size sweep,
held-out evaluation into `math10k_v2_20261203/evaluation/test.json`). Then:

1. Read the results: does any v2 router beat imitation on the held-out test by more than the
   v1 bandit (+0.20%, 95% interval +0.09% to +0.30%), with an interval above zero? Does the teacher reward or the decider warm start help; does size help?
2. If there is real progress (or, failing that, for the v1 bandit if a benchmark test is still
   worth it): implement generation with that router (compute its inputs online in the engine
   generation path) and check it reproduces the router's offline decisions on fixed histories.
3. Report: a Sonnet agent (high effort) updates the results write-up with the v2 findings.
4. Full benchmark evaluation per `report/PROTOCOL.md` (benchmarks and seeds of R2/Later
   checkpoints), batched to keep the GPU busy, against the paper's decider at the same budget.
5. Add the benchmark results to the report so they compare with the paper: accuracy with
   uncertainty (per-question paired comparison across seeds, bootstrap intervals, paired
   permutation/McNemar-style test) to say whether the router is better than chance.

Decisions (user, 2026-12-03):
- No real v2 progress over the v1 bandit: **stop**, write up the results, discuss the next
  direction with the user (no benchmarks of the v1 bandit).
- Benchmarks: the **full R2 protocol** (9 benchmarks, seeds 42/1234/2024, R2 decoding settings,
  TaH2 code prompt amendment) on TaH-plus-0.6B, router vs the checkpoint decider rerun on the
  same frozen engine; paired per-problem analysis as in "Later checkpoints".
- Router budget: **matched** to the decider's continuation rate (~2%) only.
- GPU time for this evaluation: **no limit**; maximize GPU use (batching, concurrent runs).
