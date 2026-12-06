# 10,000-problem engine-backed bandit-router results

Run of December 2, 2026 on one RTX 3090, with a held-out test collected and evaluated on December 3. It is the scaled-up successor of the [500-problem run](../math500_engine_20261201/RESULTS.md).

**Headline.** On 1,000 new problems that were never used for training or selection, the selected bandit router has a **0.20% lower token loss than the checkpoint's own decider** at the same number of second passes. The 95% interval of the gain is entirely above zero, so the gain is real, but it is small. It did not grow with more data (0.53% on 200 problems, 0.30% on 500, 0.18% on 10,000 validation problems, 0.20% on the test). The result is a *local* token-loss measurement; no answer-accuracy result is claimed.

## What is being compared

TaH-plus-0.6B is a language model that can spend a second pass (depth 2) on a token it finds hard; by default most tokens get one pass (depth 1). Something has to decide, token by token, whether a second pass is worth it. This work compares four such deciders ("routers"), all kept to the same share of second passes:

- **Imitation**: the decider shipped with the checkpoint. It was trained to imitate labels marking "hard" tokens (tokens a reference model mispredicts).
- **Entropy**: a simple rule that continues when the model's next-token distribution is most uncertain.
- **Bandit** (this work): a small network trained directly on *measured benefit*. For each token we ran both options and recorded the loss with one pass and with two. The router learns to continue where the second pass lowers the loss by more than a price λ (below).
- **Oracle**: a ceiling that continues exactly on the tokens where the second pass helped most. It reads the true answer token, so it cannot run in practice.

## Terms used below

- **Token loss (token NLL).** For each token of a reference solution, the model gives a probability to the true next token; the loss is minus the log of that probability, in nats. The mean over tokens is the score. Lower is better; 0.67 means the true token gets about 51% probability on a geometric average (e^-0.67).
- **Teacher forcing / fixed imitation histories.** The model is fed the reference solution, one token at a time, instead of its own writing. The earlier tokens and the earlier depth choices (made by the checkpoint's own imitation decider) are the same for every router, so differences come only from the decision on the current token. This is a controlled local measurement, not a free-running generation.
- **Matched continuation budget.** Routers are compared at the same share of tokens that get a second pass. Here the share is imitation's own: 2.03% on validation, 2.08% on the test. A router with a larger budget would simply be doing more work.
- **Penalty λ.** The price, in nats, charged for each second pass when training: reward of continuing = (loss with one pass − loss with two) − λ. Larger λ makes the router more selective. Five values were tried (0, 0.01, 0.05, 0.1, 0.2); λ = 0 is "continue whenever it helps at all".
- **Bootstrap interval.** Problems are resampled with replacement many times and the gain is recomputed each time; the central 95% of the results is the interval. If it excludes zero, the gain is unlikely to be luck in which problems were drawn. Resampling is by problem because tokens within one problem are not independent.
- **Oracle router.** Defined above; its numbers are an upper bound, not a target (see Ceiling).

## Setup

| Item | Value |
| --- | --- |
| Source | `open-r1/Mixture-of-Thoughts` math/train, revision `e55fa280…`, seed 42 |
| Selection | Complete solutions of at most 4,096 reference tokens with a final answer; 23,780 candidates scanned, 13,733 too long, 23 prompts too long, 21 duplicates, 3 without a final answer. Benchmark overlap screen against GSM8K and MATH500 (exact match and 5-word-shingle Jaccard ≥ 0.8) found none |
| Size | 10,000 problems, 25.61M reference tokens (length-biased towards shorter solutions) |
| Split by problem | 9,000 training, 1,000 validation |
| Stored tokens | 1 in 8 training tokens (2,885,928 rows), 1 in 4 validation tokens (636,323 rows); 3,522,251 in total |
| Per stored token | Hidden states of layers 1, 14, 28, next-token entropy and maximum probability (3,074 values, float16), plus both losses |
| Model | Frozen TaH-plus-0.6B, imitation threshold 0.9, depth cap 2 |
| Router | One hidden layer of 64 units, about 0.2M parameters; AdamW, learning rate 0.0003, batch 512, at most 100 epochs, patience 15 |
| Selection rule | λ and epoch chosen by validation loss at imitation's budget |
| Held-out test | Problems 10,001 to 11,000 of the same seeded stream (the first 10,000 are byte-identical to the training list): 1,000 new problems, 2.56M reference tokens, 641,924 stored tokens (1 in 4). Router frozen from the 10K run |

## Runtime

| Stage | Duration |
| --- | ---: |
| Reference selection | 2.9 min |
| Paired collection: 25.61M tokens at 802 tokens/s (batch 32, CUDA graphs, 20 GiB shared KV pool, 96.6% lane occupancy) | 8.87 h |
| Merge into one cache (22 GB), then history replay check | about 10 min |
| Five-penalty training sweep | 38.6 min |
| Audit, validation evaluation, generation checks | a few minutes |
| **Pipeline total (13:46 to 23:33 UTC)** | **about 9.8 h** |
| Test collection (1,000 problems, 779 tokens/s) | 54.8 min |

Collection is about 76 times faster than the 10.6 tokens/s of the 500-problem run, which is what made 10,000 problems possible.

## Checks

- **Replay.** Three problems (6,068 stored rows) were replayed without counterfactual branching: fixed histories and all action losses passed bit-exactly and the stored hidden states matched at their storage precision (`cache.verification.json`). The other 9,997 problems were not replayed individually.
- **Reproduction.** The audit and the validation evaluation reproduce the saved training reports exactly.
- **Generation smoke test.** One prompt (`What is 17 + 25?`, greedy, up to 4,096 tokens): both the imitation and bandit policies finish and end with `\boxed{42}` (727 and 620 tokens, 6.5 s and 5.5 s). This only shows that generation runs end to end; it says nothing about accuracy or speed.

## Validation: matched-budget comparison

1,000 validation problems, 636,323 tokens, 2.03% of tokens continued (12,903 tokens for imitation and for the bandit).

| Policy | Continued | Token loss |
| --- | ---: | ---: |
| Always one pass | 0% | 0.6752 |
| Entropy | 2.03% | 0.6705 |
| Imitation (checkpoint decider) | 2.03% | 0.6670 |
| **Bandit, selected (λ 0.2, epoch 32)** | 2.03% | **0.6658** |
| Always two passes | 100% | 2.0845 |

The bandit lowers the loss by 0.00119 nats per token, **0.18% relative to imitation** (0.71% relative to entropy). It is better on 537 problems, worse on 461, tied on 2; the bootstrap interval of the gain is [+0.00048, +0.00188]. Its decisions differ from imitation's at 14,192 token positions. Since λ and epoch were picked on these same problems, this validation interval is optimistic; the held-out test below is the clean check.

## Penalty sweep

Token loss at imitation's budget; the test columns use the frozen routers on the held-out problems. A negative gain means worse than imitation.

| λ | Best epoch / run | Validation loss | Validation gain | Test loss | Test gain (95% interval) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 19 / 34 | 0.6685 | −0.23% | 0.6692 | −0.25% [−0.0023, −0.0010] |
| 0.01 | 1 / 16 | 0.6687 | −0.25% | 0.6689 | −0.20% [−0.0020, −0.0007] |
| 0.05 | 1 / 16 | 0.6681 | −0.17% | 0.6680 | −0.07% [−0.0012, +0.0002] |
| 0.1 | 1 / 16 | 0.6671 | −0.01% | 0.6676 | −0.01% [−0.0007, +0.0007] |
| **0.2** | **32 / 47** | **0.6658** | **+0.18%** | **0.6662** | **+0.20% [+0.0006, +0.0020]** |

(Intervals are in nats per token. Reference: imitation 0.6670 on validation, 0.6676 on test.) Only λ = 0.2 beats imitation, on both sets. The smaller penalties lose to imitation, significantly so for λ = 0 and 0.01 on the test. For λ = 0, 0.01, 0.05 and 0.1 the validation loss is essentially flat after the first epochs (λ = 0: 0.6688 at epoch 1, 0.6685 at its best epoch 19) while the training objective keeps improving (λ = 0: −0.028 at epoch 1, −0.063 at epoch 34): extra epochs memorize the training tokens and do not generalize.

## Held-out test (primary result)

The primary comparison was fixed before looking at test data: selected router (λ 0.2) against imitation, matched at imitation's continuation rate, per-problem bootstrap. 1,000 problems, 641,924 tokens, 2.08% of tokens continued.

| Comparison | Baseline loss | Router loss | Relative gain | 95% interval (nats/token) | Problems better / worse |
| --- | ---: | ---: | ---: | --- | ---: |
| **Bandit vs imitation (primary)** | 0.6676 | 0.6662 | **0.20%** | [+0.00062, +0.00203] | 546 / 454 |
| Bandit vs imitation, validation-calibrated threshold (realized rate 2.10%) | 0.6676 | 0.6661 | 0.21% | [+0.00072, +0.00214] | 552 / 448 |
| Bandit vs entropy | 0.6710 | 0.6662 | 0.71% | [+0.00406, +0.00539] | 664 / 335 |

Other test numbers: always one pass 0.6761, imitation 0.6676, always two passes 2.0944. The gain did not shrink from validation (0.18%) to test (0.20%), so the selection on validation did not inflate it noticeably. The gain is spread thinly: the bandit wins on about 55% of problems.

## Ceiling and other budgets (validation)

The table shows token loss at four continuation budgets. The oracle needs the reference token, so part of its advantage comes from tokens where a second pass happened to move probability onto the one word that was written, which no router can foresee.

| Continued tokens | Oracle | Entropy | Bandit λ 0.2 | Bandit λ 0 |
| ---: | ---: | ---: | ---: | ---: |
| 2.03% (imitation) | 0.5214 | 0.6705 | **0.6658** | 0.6685 |
| 5% | 0.3951 | 0.6634 | **0.6574** | 0.6599 |
| 10% | 0.2841 | 0.6549 | 0.6706 | **0.6482** |
| 20% | 0.2563 | **0.6729** | 0.7737 | 0.6940 |

- At imitation's budget the oracle reaches 0.5214, 21.8% below imitation (22.3% on the test). Imitation and the bandit capture only about 5% and 6% of the oracle's gain over always-one-pass (test: 5.4% and 6.3%). The unconstrained oracle continues on 14.9% of tokens and reaches 0.2562.
- A realistic ceiling is lower than the oracle's and needs the expected losses under a stronger teacher, which are being collected (see In progress).
- More passes help only up to a point. The loss keeps falling until about 10% of tokens are continued (best 0.6482 with λ = 0, 4.0% below always-one-pass and 2.8% below imitation, at five times imitation's compute) and rises again past about 20%; always-two-passes is about three times worse than always-one-pass. A router meant for a different budget must be trained and selected for it: λ = 0.2 is the best of the five routers at 2% and 5%, but λ = 0 is best at 10%, and entropy is best at 20%.
- Each router overestimates its own benefit. For the selected router the training objective expects a net reward of 0.0079 per token on validation and the realized reward is 0.0054 (λ = 0: expected 0.0274, realized 0.0067). Its estimates cannot be taken at face value.

## Why a different result from the checkpoint decider is expected

The checkpoint decider and the bandit differ in objective, input and size. The decider imitates labels of tokens a reference model mispredicts: it is trained to say "this token is hard", not "a second pass will help here". It reads hidden layers 0, 7, 13, 20, 26 and the top-100 logits through six residual blocks of width 256 (about 4.8M parameters). The bandit optimizes the measured benefit of the second pass net of its cost, but with a much smaller network (about 0.2M parameters) and fewer inputs (hidden layers 1, 14, 28, entropy, maximum probability). That the small bandit network still edges out the larger decider is consistent with the objective mattering; whether its smaller inputs and size are the limit is what the in-progress work below tests.

## Scale trend

| Run | Problems | Gain over imitation | Evidence |
| --- | ---: | ---: | --- |
| MATH-200 | 200 | 0.53% | validation, selected on the same set |
| Engine, 500 | 500 | 0.30% | 50 validation problems, interval includes zero |
| Engine, 10K | 10,000 | 0.18% | 1,000 validation problems, interval above zero |
| Engine, 10K, held-out | 10,000 | 0.20% | 1,000 untouched test problems, interval above zero |

More data narrowed the uncertainty but did not increase the gain, and training saturates within a few epochs; the limit seems to be what this router can see and learn, not how much data it has.

## Limitations

- The metric is local next-token loss on fixed histories, not answer accuracy and not free-running generation; a better token loss does not by itself mean more problems solved. Only one smoke-test generation exists.
- Data is Mixture-of-Thoughts math only, restricted to solutions of at most 4,096 tokens, so shorter solutions are over-represented.
- λ, epoch and thresholds were selected on validation; the held-out test is the unbiased check, and every λ evaluated on it is reported above.
- The gain is small in absolute terms (0.0013 nats per token) and is measured at one budget.

## In progress

Not yet available:

- **Router-size sweep:** widths 128 and 512, depths 1, 2, 4 and 8, and a router with the checkpoint decider's backbone shape, on the same cache. It tests whether capacity alone matters with the current inputs.
- **Teacher pass:** TaH-plus-1.7B run over all reference tokens to give less noisy expected losses and a more realistic ceiling.
- **Collection v2:** richer inputs (the decider's layers and top-100 logits, more per-token statistics) and teacher-expected losses as training targets, with a warm start from the checkpoint decider. Plan: [PLAN_FEATURES.md](../PLAN_FEATURES.md).

## Artifacts

Data live outside the repository in `/mnt/windows/TaH-data/`:

- `math10k_engine_20261202/`: `references.jsonl` and manifest, `collection.json`, `cache.pt` (22 GB) with per-problem `shards/`, `cache.verification.json`, `training/` (checkpoints, reports, learning curves, `summary.json`, `audit.json`, `selected_router.pt`), `evaluation/validation.json`, `generation_*.json`, `logs/`.
- `math10k_test_20261203/`: test references and manifest, `collection.json`, `cache.pt`, `evaluation/test.json`.

Evaluation (oracle, entropy and bandit at matched budgets, bootstrap) comes from `research/bandit_router/evaluate_test.py`, with `--split validation` for the validation tables and the test split for the held-out numbers.
