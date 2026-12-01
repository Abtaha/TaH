# 500-problem engine-backed bandit-router results

Run completed December 1, 2026 at 11:46 UTC on the KAIST L40S-24Q server. This is the Phase 0 rerun of the November 10 engine experiment, which crashed during collection (see [ENGINE_EXPERIMENT_20261110.md](../ENGINE_EXPERIMENT_20261110.md)). This run used the prefill custom-mask bounds fix (commit `68bee01`) and completed without errors.

The selected router has a slightly lower **local validation token loss** than imitation at the same continuation budget. The improvement is small, and the 50 validation problems were also used for selection, so it is not established. No answer-accuracy result is claimed.

## Setup

- Source: `TaH-new-inference` at commit `5a0308b`; `--backend engine`.
- Model: frozen `TaH-plus-0.6B` (loaded from `/root/TaH/models/TaH-plus-0.6B`), imitation threshold 0.9, depth cap 2.
- Data: 500 problems from `open-r1/Mixture-of-Thoughts` math/train, revision `e55fa28006c0d0ec60fb3547520f775dd42d02cd`, seed 42.
  - Complete solutions only, up to 1,024 reference tokens and 512 prompt tokens.
  - 40,481 candidates scanned: 39,976 too long, 2 without a final answer, 1 prompt too long, 1 benchmark overlap, 1 duplicate.
  - 401,685 paired reference tokens. `references.jsonl` is byte-identical to the November 10 selection (reference sha256 `f37d803e…`).
  - The length cap selects shorter-than-typical MoT solutions, so the sample is length-biased.
- Split by problem, seed 42: 450 training problems (360,865 tokens), 50 validation problems (40,820 tokens).
- Features: hidden states of layers 1, 14 and 28, plus next-token entropy and maximum probability (3,074 values), stored as float16. Both action losses are stored as float32.
- Training: 64-unit MLP; AdamW, learning rate 0.0003, weight decay 0.001, batch size 512, at most 100 epochs, patience 15, 4 CPU threads.
- Penalty sweep λ ∈ {0, 0.01, 0.05, 0.1, 0.2}. Checkpoints and λ were selected by hard-policy validation token loss at imitation's continuation budget.

## Runtime

| Stage | Duration |
| --- | ---: |
| Reference selection | 8.5 min |
| Paired collection (eager, batch 1, ~10.6 tokens/s) | 10.53 h |
| History replay check | 2.6 min |
| Five-penalty training sweep | 11.3 min |
| Audit and two generation checks | 1 min |
| **Total** | **10.92 h** |

Collection dominated the runtime. The GPU was about 17% busy and used 2.7 GB during collection. `shards/` and `cache.pt` are 2.4 GB each.

## Checks

- Replay: the first 3 problems (2,707 tokens) were replayed without counterfactual branching. Fixed histories and imitation-action losses passed; depth-1 hidden features were bit-exact at storage precision (`cache.verification.json`). The other 497 problems were not replayed individually.
- `training/audit.json` reproduces the saved report for the selected checkpoint.

## Matched-budget comparison

Loss is mean reference-token negative log likelihood in nats per token; lower is better. All policies are evaluated as local actions on the same fixed imitation histories, not as free-running generations.

| Policy | Continued tokens | Average depth | Validation token loss |
| --- | ---: | ---: | ---: |
| Always STOP | 0% | 1.00000 | 0.671135 |
| Entropy | 1.8962% | 1.01896 | 0.667232 |
| Imitation | 1.8962% | 1.01896 | 0.662003 |
| **Bandit, selected (λ 0.2, epoch 26)** | 1.8962% | 1.01896 | **0.660011** |
| Always CONTINUE | 100% | 2.00000 | 2.066821 |

- Imitation and bandit each continue on 774 of 40,820 validation tokens; their decisions differ at 914 positions.
- Bandit reduces token loss by 0.001992 nats per token, **0.30% relative to imitation**. The 200-problem run reported 0.53%.
- Per problem: bandit is better on 27, worse on 21, tied on 2.
- The descriptive problem-level bootstrap interval for the gain is [−0.00085, +0.00477] and includes zero. Because the checkpoint, λ and threshold were selected on these same 50 problems, it is not an independent confidence interval and supports no significance claim.

## Penalty sweep

| λ | Best epoch | Epochs run | Bandit loss at matched budget | vs imitation (0.662003) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4 | 19 | 0.662299 | worse |
| 0.01 | 4 | 19 | 0.662438 | worse |
| 0.05 | 4 | 19 | 0.661691 | better |
| 0.1 | 19 | 34 | 0.662231 | worse |
| **0.2** | **26** | **41** | **0.660011** | **better** |

Three of the five penalties do not beat imitation, so choosing the best of five on the same validation set adds selection optimism. Learning curve for λ 0.2:

| Epoch | Training objective (lower is better) | Matched-budget validation token loss |
| ---: | ---: | ---: |
| 0 | 0.764349 | 0.691354 |
| 10 | −0.007893 | 0.664191 |
| 26, selected | −0.033610 | **0.660011** |
| 41, stopped | −0.045041 | 0.661775 |

Training reward kept improving after epoch 26 while validation loss worsened; the saved checkpoint is epoch 26.

## Other continuation budgets (selected router)

| Continued tokens | Bandit | Entropy |
| ---: | ---: | ---: |
| 1.9% (imitation's budget) | **0.660011** | 0.667232 |
| 5% | 0.662279 | **0.660343** |
| 10% | 0.698168 | **0.649161** |
| 20% | 0.801754 | **0.667301** |
| 30% | 0.921020 | **0.841587** |
| 50% | **1.206036** | 1.402077 |

The selected router is only strongest at the budget it was tuned for. At 5–30% continuation, the simple entropy rule is better. A router meant for other budgets needs to be selected for them.

## Generation checks

Greedy decoding on `What is 17 + 25?` with a 512-token cap, using the engine with CUDA graphs. The selected policy also controls prefill.

| Policy | Finish | Generated tokens | Average depth | Continued tokens | Runtime | Decode steps on CUDA graphs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Imitation | length cap, no final answer | 512 | 1.0156 | 8 | 4.01 s | 519 / 519 |
| Bandit | EOS, `\boxed{42}` | 478 | 1.0230 | 11 | 3.85 s | 489 / 489 |

Imitation went back and forth between 42 and 44 and was truncated. Bandit finished with the correct answer. This is a single prompt: an execution check, not an accuracy or latency comparison.

## Artifacts

In this directory:

- `references.jsonl`, `references.manifest.json`: selected problems and the selection record.
- `collection.json`: source and checkpoint hashes, collection settings.
- `shards/`: one file per problem. `cache.pt`: all problems merged.
- `cache.verification.json`: replay check.
- `training/`: per-λ checkpoints, reports and learning curves; `selected_router.pt`, `summary.json`, `audit.json`, `config.json`.
- `generation_imitation.json`, `generation_bandit.json`, `experiment.log`, `status.json`.

Reproduce the audit from `/root/TaH-new-inference`:

```bash
.venv-tah/bin/python -m research.bandit_router.audit_results \
  --run-dir research/bandit_router/math500_engine_20261201
```

## Implications for the 10K run

- The local gain over imitation is small (0.30%) and not separated from zero on 50 validation problems. More problems are needed for both training and a more reliable validation set.
- Collection at ~10.6 tokens/s and ~6 KB per token does not scale to 10K problems. Faster collection and smaller per-token storage are required.
- Only about 1,212 MoT math problems fit the 1,024-token cap, so a 10K run needs a higher cap; the length bias changes with it.