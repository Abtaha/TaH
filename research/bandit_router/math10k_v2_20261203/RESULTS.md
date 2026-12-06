# Collection v2: richer inputs, a teacher-based reward and a better training objective

Run of December 3-4, 2026 on one RTX 3090 (collection, teacher pass) and the same machine for training. It is the sequel of the [10,000-problem run](../math10k_engine_20261202/RESULTS.md) and follows the plan in [PLAN_FEATURES.md](../PLAN_FEATURES.md).

**Headline.** On 1,000 problems never used for training or selection, the router chosen on validation has a **0.46% lower token loss than the checkpoint's own decider** (imitation) at the same number of second passes; the 95% interval of the gain is [+0.00241, +0.00376] nats per token, well above zero. The previous bandit router gained 0.20-0.23%, so the gain roughly doubled. The main cause is not more input or more data but a change of training objective that stops large routers from collapsing. A more realistic ceiling (the "teacher oracle") is about 2.7% below imitation, so the winner captures about a sixth of what is locally possible. As before this is a *local* token-loss measurement; no answer-accuracy result is claimed yet.

## What is being compared

TaH-plus-0.6B is a language model that can spend a second pass (depth 2) on a token it finds hard; by default a token gets one pass. A *router* decides, token by token, whether the second pass is worth it. All routers below are held to the same share of second passes. Terms (the first five are as in the earlier run):

- **Token loss (token NLL).** Minus the log of the probability the model gives to the true next token of a reference solution, averaged over tokens, in nats. Lower is better. It is measured by *teacher forcing*: the model reads the reference solution, and the earlier tokens and depth choices (made by the checkpoint's decider) are identical for every router, so only the decision on the current token differs.
- **Imitation.** The decider shipped with the checkpoint, trained to imitate labels of "hard" tokens. It is the baseline.
- **Bandit router.** A network trained on *measured benefit*: for every stored token we know the loss with one pass and with two, and the router should continue when the gain exceeds a price λ (reward of continuing = loss with one pass - loss with two - λ).
- **Matched continuation budget.** Routers are compared at the same share of tokens continued: imitation's own, 2.03% on validation and 2.08% on the test. The router's score threshold is set to hit exactly that share.
- **Bootstrap interval.** Problems are resampled with replacement many times and the gain recomputed each time; the central 95% of the results is the interval. If it excludes zero, the gain is unlikely to come from which problems happened to be drawn. Resampling is per problem because tokens within a problem are not independent.
- **Teacher model.** A larger model of the same family, TaH-plus-1.7B, read over every reference token. Its next-token probabilities are a better picture of "what could plausibly come next" than the single reference token.
- **Teacher-expected loss.** For a token, the loss of an action (one or two passes) averaged over the teacher's top-20 candidate tokens, weighted by the teacher's probabilities (renormalized to sum to one): minus the sum over candidates of q·log p, with q the teacher's and p the 0.6B model's probability. The single-token reward is noisy: if a second pass moves probability to another sensible token, the reward is strongly negative although nothing went wrong. The expected loss averages that out.
- **Bandit objective vs logistic objective.** Both want the router to continue exactly where the reward is positive. The *bandit* objective minimizes -σ(s)·reward (σ the sigmoid of the router's score s); its gradient vanishes once scores saturate, and since most rewards are negative it can push every score to -infinity and stop learning. The *logistic* objective treats the choice as a classification (continue if reward > 0), weighted by how large the reward is, |reward|·BCE(s, reward > 0); its gradient does not vanish. Both have the same decision boundary.
- **Warm start.** The router has the checkpoint decider's architecture and inputs and is initialized with the decider's trained weights, so before any training it already behaves like imitation, and training can only move away from it if that improves validation loss.
- **Oracle ceilings.** Rules that pick the tokens where the second pass helps most, using information no real router has. The *reference oracle* uses the reference token; the *teacher oracle* uses the teacher's expected losses. Both are scored on the reference token loss.
- **Multiple comparisons.** The more routers are tested, the more likely one looks good by luck; see the discussion below.

## Setup

| Item | Value |
| --- | --- |
| Problems | The same 10,000 problems as the earlier run: 9,000 training, 1,000 validation (25.61M reference tokens); held-out test: 1,000 new problems (2.56M tokens) |
| Teacher pass | TaH-plus-1.7B, top-20 next tokens per reference token (same tokenizer, checked by file hash), 10,000 problems, 3.0 GB |
| Stored per token (every token) | 15 values: first-pass entropy, top-1 to top-5 probabilities, checkpoint decider's probability and logit, second-pass entropy and top-1 probability, the two KL divergences between the one- and two-pass predictions, both teacher-expected losses, top-20 teacher mass; plus the top-100 first-pass logits |
| Stored per sampled token | Hidden states (1,024 values, float16) of layers 0, 1, 7, 13, 14, 20, 26, 28; 1 in 8 training tokens (2,885,928 rows), 1 in 4 validation tokens (636,323 rows) |
| Router inputs ("all") | Those eight layers, top-100 logits and eight values known *before* the second pass (entropy, top-1 to top-5 probabilities, decider probability and logit); "v1": layers 1, 14, 28, entropy, max probability; "decider": layers 0, 7, 13, 20, 26 and top-100 logits |
| Training | AdamW, learning rate 0.0003, weight decay 0.001, batch 512, at most 30 epochs, patience 5, seed 42; λ in {0, 0.05, 0.2}; λ and epoch chosen by validation loss at imitation's budget; rows streamed from disk |
| Held-out test | 641,924 stored tokens (1 in 4), 2.08% continued at imitation's rate; routers frozen before it was read |

Only values available before the second pass can be router inputs; second-pass statistics and teacher losses are targets and diagnostics only (the code refuses them as inputs).

## Runtime and checks

| Stage | Duration |
| --- | ---: |
| Teacher pass, 25.6M tokens at 3.1-3.4k tokens/s (two logged segments, derived sum) | about 2.1 h |
| v2 collection of 10,000 problems: 3,522,251 rows, 705 tokens/s average, batch 32, CUDA graphs, 18 GiB KV pool, 87.7% lane occupancy | 10.1 h |
| Packing into memory-mapped columns (train and validation) | about 9 min |
| Twelve trainings (8 to 61 min each; sum of the logged minutes) | about 6.4 h |
| Held-out evaluation of all twelve | a few minutes |

Collection is 12% slower than v1's 802 tokens/s (derived), the price of the extra per-token statistics and the smaller KV pool. The teacher reference loss is lower than the student's, as it should be for a larger model: on the 499 problems whose values the log records (every 20th problem) the teacher's mean reference-token loss is 0.642, against 0.675 for the 0.6B model on the validation problems (different problems, so indicative only); the teacher's top-20 candidates carry 99.96% of its probability on average (lowest logged 99.4%).

- **Bit-exact replay.** A replay of three problems without counterfactual branching reproduced fixed histories, all action losses, features and every new per-token value bit for bit: 6,068 rows for the 10K run, 10,034 rows for the test collection. Other problems were not replayed individually.
- **Warm start.** The float32 copy of the decider differs from the stored bf16 decider decisions by 0.0103 in logit on average (maximum 0.0716) and flips 0.051% of decisions at imitation's threshold.

## Result: the twelve trainings on the held-out test

Each row is one training (router, inputs, reward, objective); the λ and epoch are the training's own validation choice. Loss is at imitation's budget, relative gain is against imitation (validation 0.66699, test 0.66755; the validation gain is derived), the interval is in nats per token, and "better / worse" counts problems.

| Training | Params | Inputs | Reward | Objective | λ / epoch | Val loss (gain) | Test loss | Test gain [95% interval] | Better / worse |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| v1_reference (v1 replica) | 0.20M | v1 | ref. token | bandit | 0.2 / 11 | 0.66597 (+0.15%) | 0.66602 | +0.23% [+0.0009, +0.0022] | 535 / 463 |
| v1_teacher | 0.20M | v1 | teacher | bandit | 0.2 / 8 | 0.66588 (+0.17%) | 0.66550 | +0.31% [+0.0014, +0.0027] | 581 / 418 |
| v1_teacher_logistic | 0.20M | v1 | teacher | logistic | 0.2 / 5 | 0.66513 (+0.28%) | 0.66566 | +0.28% [+0.0012, +0.0026] | 565 / 434 |
| all_teacher | 2.3M | all | teacher | bandit | 0.05 / 7 | 0.66754 (-0.08%) | 0.66759 | -0.01% [-0.0006, +0.0006] | 503 / 495 |
| all_teacher_logistic | 2.3M | all | teacher | logistic | 0.2 / 3 | 0.66504 (+0.29%) | 0.66473 | +0.42% [+0.0022, +0.0035] | 610 / 384 |
| all_teacher_w64_d1_logistic | 0.53M | all | teacher | logistic | 0.2 / 5 | 0.66485 (+0.32%) | 0.66489 | +0.40% [+0.0020, +0.0034] | 598 / 400 |
| all_teacher_w256_d7_e4_logistic | 5.3M | all | teacher | logistic | 0.2 / 3 | 0.66493 (+0.31%) | 0.66439 | +0.47% [+0.0025, +0.0038] | 610 / 385 |
| all_teacher_w512_d8_logistic | 6.1M | all | teacher | logistic | 0.2 / 3 | 0.66493 (+0.31%) | 0.66425 | +0.49% [+0.0026, +0.0040] | 616 / 382 |
| all_teacher_w1024_d4_logistic | 11.7M | all | teacher | logistic | 0.2 / 3 | 0.66494 (+0.31%) | 0.66426 | +0.49% [+0.0026, +0.0040] | 616 / 382 |
| decider_warm_reference | 4.9M | decider | ref. token | bandit | 0 / 0 | 0.66691 (+0.01%) | 0.66759 | -0.01% [-0.0002, +0.0001] | 125 / 127 |
| decider_warm_teacher | 4.9M | decider | teacher | bandit | 0 / 0 | 0.66691 (+0.01%) | 0.66759 | -0.01% [-0.0002, +0.0001] | 125 / 127 |
| **decider_warm_teacher_logistic (selected)** | 4.9M | decider | teacher | logistic | 0.2 / 14 | **0.66435 (+0.40%)** | **0.66446** | **+0.46% [+0.0024, +0.0038]** | **600 / 397** |

(Row sizes: width 64 / depth 1 unless named; `all_teacher` is width 256, depth 4. Always one pass: 0.6752 validation, 0.6761 test. Imitation: 0.6670 validation, 0.6676 test. Always two passes: 2.0845 and 2.0944. Entropy at imitation's budget: 0.6710 on test.)

**Selection.** The winner was fixed before reading the test, by the rule "lowest validation loss at imitation's budget": `decider_warm_teacher_logistic` (0.66435 on validation against imitation's 0.66699). On the test it is better than imitation on 600 problems, worse on 397, tied on 3, and better than the entropy rule by 0.97% (interval [+0.0058, +0.0072]). Using the threshold calibrated on validation instead of an exact matched rate gives the same result (+0.46%, [+0.0024, +0.0037]).

**Extra paired test against the v1-style router.** The same selected router against the v1 replica (`v1_reference`, λ 0.2), both matched at imitation's rate on the test: loss 0.66446 against 0.66602, gain +0.233%, interval [+0.00093, +0.00220] nats, better on 564 problems, worse on 433, tied on 3. So the improvement over the earlier router is itself clearly above zero. (The v1 replica was retrained here with the v2 pipeline and gets +0.23% on the test; the earlier run's +0.20% is the same kind of router, trained with more epochs and five penalties.)

**Multiple comparisons.** Twelve routers were evaluated on the test, so some would look good by chance even if none were really better. Three things limit this concern. First, the winner was chosen on validation, not on the test; it is not even the nominal test-best (the width 512 and 1,024 routers are 0.0002 nats better, far inside the intervals). Second, the result does not hinge on one pick: all seven trainings with the logistic objective (six with richer inputs, one on v1 inputs) and the other two v1 routers have intervals above zero, and the winner's lower end (+0.0024) is clear of the v1 replica's upper end (+0.0022). Third, the intervals are per problem and the gain is consistent in sign over the problems (60% of problems better, 40% worse). What the check cannot remove: all twelve share the same 1,000 test problems, so their agreement is not twelve independent confirmations, and the interval of the winner itself is not widened for the number of looks. The benchmark evaluation on new problems (below) is the independent check.

## What mattered

- **The objective matters most.** With the bandit objective, routers with the richer inputs do not learn: `all_teacher` ends at -0.01% (λ 0.05) and, at λ 0.2, collapses to loss 0.689 on validation (best epoch 1), 3.27% *worse* than imitation on the test (interval [-0.0231, -0.0205]). Switching only the objective to logistic gives +0.42% for the same network. The size sweep of the earlier run showed the same failure: its large routers ended at validation loss 0.686-0.697 (imitation 0.667, always one pass 0.675). A separate check on 400K rows (width 512, depth 4, v1 inputs, CPU) before the overnight run: bandit objective validation loss 0.684 / 0.692 / 0.692 at λ 0 and 0.688 / 0.698 / 0.698 at λ 0.2 over epochs 1-3, with mean scores around -12 to -14; logistic 0.6713 / 0.6711 / 0.6722 (λ 0) and 0.6709 / 0.6697 / 0.6712 (λ 0.2), mean scores -2 to -3; imitation 0.6705 on that validation subset. The small v1 router does not saturate, so for it the objective makes no visible difference (+0.31% bandit, +0.28% logistic).
- **The teacher reward helps a little.** For the small v1 router, replacing the one-token reward by the teacher-expected one moves the test gain from +0.23% to +0.31% (bandit objective); both intervals overlap, so this is suggestive, not established.
- **Richer inputs help moderately.** The width 64 router on all inputs (0.53M parameters) gains +0.40%, against +0.28-0.31% for the 0.20M router on v1 inputs.
- **Size barely matters once training works.** From 0.5M to 11.7M parameters the test gain stays between +0.40% and +0.49%, and the larger routers peak at epoch 3.
- **The decider warm start works only with the logistic objective.** With the bandit objective the warm-started decider never leaves its start: the best epoch is 0 for all three λ, so the router *is* imitation up to its 0.051% flipped decisions (test gain -0.01%, 748 of 1,000 problems tied). With the logistic objective it improves for 14 epochs and gives the best validation loss. Warm start versus a random start with the same inputs is not separated (+0.46% against +0.42-0.49%).
- **Penalty.** Within each logistic training λ 0.2 is best (winner, validation: 0.66562 at λ 0, 0.66530 at 0.05, 0.66435 at 0.2); the earlier run also favoured the largest penalty.

## Ceilings and other budgets (test)

Token loss on the test at four continuation budgets; the routers are the trained ones with the threshold set to each budget (budgets other than imitation's were not used for selection).

| Continued tokens | Reference oracle | Teacher oracle | Entropy | v1 replica | Selected router |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2.08% (imitation; imitation 0.6676) | 0.5189 | 0.6496 | 0.6710 | 0.6660 | **0.6645** |
| 5% | 0.3958 | 0.6276 | 0.6645 | 0.6584 | **0.6558** |
| 10% | 0.2840 | 0.6086 | 0.6560 | 0.6653 | **0.6483** |
| 20% | 0.2555 | 0.6064 | **0.6724** | 0.7561 | 0.6735 |

- **The reference oracle is mostly noise.** At imitation's budget it is 22.3% below imitation, but when its choices are scored by the teacher-expected loss they are *worse* than imitation's (0.519 against 0.437, test), i.e. it picks tokens where the second pass happened to move probability onto the one token that was written. Its numbers are not a target.
- **The teacher oracle is a more realistic ceiling.** It reaches 0.6496, 2.7% below imitation (0.0180 nats; the same on all 2.56M test tokens: 0.6483 against imitation's 0.6671). The selected router's gain of 0.00309 nats is about 17% of that (derived, "about a sixth"). Unconstrained, the reference oracle continues on 15.0% of tokens (0.2554) and the teacher oracle on 12.2% (0.6062).
- **Other budgets.** The selected router is the best of the compared rules at 5% and 10% (0.6558 and 0.6483 against entropy's 0.6645 and 0.6560), but past about 10% it loses its advantage: at 20% entropy is better (0.6724 against 0.6735). A router for a different budget must be trained and selected for it.

## Limitations

- The metric is local next-token loss under teacher forcing on fixed imitation histories, not answer accuracy and not free-running generation; a lower loss does not by itself mean more problems solved. Generation with a v2 router (computing its inputs while generating) is not implemented.
- Data is Mixture-of-Thoughts math only, with solutions of at most 4,096 tokens (short solutions over-represented).
- One seed per training: differences of about 0.0002 nats between trainings, such as among the large routers, are not meaningful.
- The twelve trainings share one validation set and one test set; see the multiple-comparison discussion.
- Teacher-expected loss uses the teacher's top-20 candidates (99.96% of its mass on average); the teacher is a stronger model, not ground truth.
- The gain is small in absolute terms (0.0031 nats per token) and measured at one budget.

## Benchmarks

The selected router was exported as a checkpoint (`models/TaH-plus-0.6B-bandit-v2`) and compared with the checkpoint decider on the nine R2 benchmarks (three seeds, the authors' decider threshold 0.85, router threshold calibrated to the decider's second-pass share on the models' own generations). At matched budget it does not improve accuracy: the nine-benchmark average is -0.19 percentage points, no benchmark is significant after Holm correction, and the one robust effect is a loss on MBPP+ with the harness code prompt. Details, tables, data and reproduction steps: [`report/3-bandit-router/`](../../../report/3-bandit-router/README.md).

## Artifacts

Data live outside the repository in `/mnt/windows/TaH-data/`:

- `math10k_engine_20261202/`: the references, `teacher/` (TaH-plus-1.7B top-20 per token, `teacher.json`), `logs/teacher.log`, `sweep/log.txt` (the earlier router-size sweep).
- `math10k_v2_20261203/`: `collection.json`, `shards/`, `verification.json`, `packed/` (memory-mapped columns), `train/<name>/` (config, per-λ reports and curves, `summary.json`, selected router) for the twelve trainings, `evaluation/test.json` (all comparisons above), `logs/`.
- `math10k_test_v2_20261203/`: the held-out test collection and `packed/` (641,924 rows, 2,562,490 tokens; replay check in `logs/verify.log`).

Code: `teacher.py`, `engine_batch_v2.py`, `pack_v2.py`, `data_v2.py`, `router_v2.py`, `train_v2.py`, `evaluate_v2.py` in `research/bandit_router/`; the method is described in the "Collection v2, packed data and streaming training" section of `README.md`.
