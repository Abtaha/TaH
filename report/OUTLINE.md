# Final report outline: what goes in, what is cut

Plan for the LaTeX report (Overleaf). The chapters under `report/` hold the evidence; this file decides which of
their results the final text uses, to stay within the length limit. Rule: a result goes in when it is positive,
or when it is negative but explains something the story needs (a ceiling, a baseline, why a method cannot win).
A check that came out "nothing" and explains nothing is cut, even if a chapter records it.
Numbers here are pointers; the text takes them from the chapters' generated tables.

## 1. Engine (`1-engine/`)

In:
- Speed: 20.7x the reference implementation at a 4,096-token cap on an RTX 3090, with less peak memory
  (18.6 vs 20.4 GiB); 693-1,050 tok/s at 8,192 tokens on long-reasoning benchmarks. Main engineering result.
- R1-O numerical validation against an fp32 oracle: PASS within the pre-registered 10% margin. The headline
  correctness claim.
- R1 accuracy on independent samples: one sentence, as a limitation (+1.3 pp, equivalence to ±3 pp not
  shown for lack of power, not a defect).
- Robustness (swap/restart give identical outputs; runs on a second GPU type): one sentence.

Cut (stay in the chapter/appendix only): `torch.compile` (off; slower and fails parity), the demoted
maximum-rule tail criterion, the withdrawn coupled ±1 pp test, Level 0/1 mechanism checks beyond one line,
the old G-ACC gate and the WP9c long-context diagnosis.

## 2. Baseline reproduction (`2-baseline/`)

In:
- TaH+ 1.7B on nine benchmarks, three seeds: 8 of 9 reproduce, average 53.4% [51.3, 55.4] vs paper 53.7%.
- GPQA-Diamond below the paper (34.2 vs 39.4): one sentence with the binomial-error caveat.
- Code prompt: the harness prompt makes the model write code without reasoning (MBPP+ 38.1 vs 57.5); with
  the TaH2 prompt MBPP+ 56.1 and HumanEval+ 54.7. One short paragraph (it explains why the prompt changed).

Cut: the failure taxonomy details (wrong-function-name counts, capped answers per seed), run telemetry.

## 3. Learned decider for TaH+ 0.6B (`3-bandit-router/`)

In:
- Method in brief (rewards from a teacher, logistic objective, warm start from the checkpoint decider).
- Model names: "router" = our bandit-trained decider (v2); "decider" = the original decider of the released
  TaH+ 0.6B checkpoint. All results below are TaH+ 0.6B.
- Offline result (router vs decider): +0.46% token loss at the same share, against a teacher-oracle ceiling of +2.69%.
- Operating point: the published configs use threshold 0.85 (not 0.9); at 0.85 our run matches the authors'
  second-pass share but is 3.9 pp below their MATH500 (grading ruled out). Needed so readers trust the setup.
- Matched second-pass share in free generation (calibration): one sentence, as method.
- Central result (router minus decider): nine benchmarks, three seeds, -0.19 pp [-1.08, +0.69], nothing significant after Holm.
  The MBPP+ harness-prompt loss (-3.88 pp): one sentence.
- Why there is little to win (the explanation of the null):
  - fixed-depth baselines (the released checkpoint, no router): one pass everywhere costs -1.1 / -0.4 pp (GSM8K / MATH500, within noise); two
    passes everywhere collapse MATH500 to 2%;
  - per-token: a second pass helps 15% of all tokens and only ~62-64% of the chosen ones, whether the decider,
    the router or the teacher oracle chooses them.

Cut: export/parity numbers (one clause at most), the bandit-objective collapse, router vs entropy-rule
overlap (7b), the exploratory 0.9-threshold run beyond the one sentence above.

## 4. Can a better second pass help? (no chapter yet; to be written)

In (once final):
- Statistical power: at our 3 seeds the smallest detectable difference is ~2 points; detecting 1 pp
  needs ~12 seeds on GSM8K and ~36 on MATH500. Frames every null result in chapters 3-4. The twelve-seed GSM8K
  comparison (R3) is done and is in chapter 3 (section 8): +0.39 pp [-0.32, +1.07], no improvement claimed.
- Second pass distilled toward stronger teachers (TaH+ 1.7B, then Qwen3-8B): offline the adapter gets much
  better (cross-entropy 3.08 -> 2.11; the second pass helps 60% -> 81% of chosen tokens) but accuracy does
  not move, and with Qwen3-8B answers get longer and hit the token cap far more often (+22 pp on GSM8K).
- Mechanism of the longer answers: the 8B teacher puts more probability on hesitation/re-check words
  ("Wait", "However") than TaH+ (1.92% vs 1.49% of mass); the 0.6B learns to start re-checks it cannot
  finish and loops. Replacing only those ~31 discourse-marker tokens with the 1.7B's probabilities removes
  most of the extra capping (+22 -> +4.9 pp). A clear, positive mechanistic finding.
- Token cap (done, `4-second-pass/`): the 4,096 / 8,192 caps cost about 1 pp (long-cap runs at 16,384, both
  benchmarks); the claim that about half of capped answers are repetition loops is not in the chapter (its
  8-gram metric was exploratory and is not regenerable from `data/`).
- Ceiling test (done): second-pass tokens sampled from TaH+ 1.7B in free generation, +6.7 pp GSM8K and
  +4.6 pp MATH500 (one seed). Upper bound for any improvement of the second pass alone.
- Capacity and data (done): an adapter trained on the 1.7B's top token memorises 200 problems (99.7% top-1
  agreement) but generalises only to ~+7 pp over the first pass; 18x more data adds ~1.3 pp. The missing
  information is not in the 0.6B first pass; this is why distillation cannot help.
- Agreement in free generation (done): at its second-pass tokens the original loses agreement with the 1.7B
  (47% to 34%); distilled adapters only neutralise that.
- Discussion with the paper: its own ablation (1.7B, Table 7) puts the inference-time value of the second
  pass at ~3 pp, about half of TaH+'s gain, the rest living in first-pass weights trained jointly; so a
  better decider or adapter on a frozen model can only move a fraction of that.

- Beyond the offline objective, together with the practical limits met: on-policy retraining of the
  router on its own answers (one round, 4,000 questions) and sequence-level RL on answer correctness (REINFORCE,
  24 steps) did not change GSM8K/MATH500 accuracy at three seeds (RL: -0.5 / +1.5 pp vs the decider, both CIs
  include 0). One short section on why these could not be pushed further on one 24 GB GPU: every RL step needs
  many full answers per problem (rollouts of thousands of tokens), so only a few dozen steps fit; each on-policy
  round needs a new collection + teacher pass; and every comparison needs several seeds to detect ~1-2 pp.

Cut: the alternating rounds that changed nothing beyond the three rows kept in chapter 4 (distilled from TaH+ 1.7B,
from Qwen3-8B, restyled 8B teacher); alt-fin / finished-only data without a new teacher, self-teacher,
and the q8s06 variant (no benchmarks) stay out.

## Housekeeping before writing

- Done: chapter 3 is the home of router results up to the benchmarks; chapter 4 holds items 7-11 of the research
  README, which now points to both chapters.
- Done: chapter 3 states that the 2.08% share (teacher-forced reference text, threshold 0.9) and the 4.84% share
  (free generation, threshold 0.85) are different quantities.
- Done: chapter 3 template phrasing fixed ("positive only in decile 10", "behind the entropy rule at the 20% share only").
- PROTOCOL.md defines R2 for 1.7B; record the 0.6B / threshold-0.85 variant there, not only in chapter 3.
