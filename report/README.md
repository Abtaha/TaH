# Research report evidence

The [evaluation protocol](PROTOCOL.md) defines confirmatory workloads, seeds and
analysis. Chapters curate the results used in the research report; the
[chapter format](AGENTS.md) defines provenance and reproducibility requirements.

| Chapter | Contents | Status |
| --- | --- | --- |
| [Engine](1-engine/README.md) | Design, reference self-noise, mechanism checks, performance, robustness, confirmatory accuracy (R1) and negative results | R1-O numerical validation complete (PASS within the registered 10% margin); independent R1 accuracy equivalence not shown (underpowered); coupled ±1 pp accuracy test withdrawn before data |
| [Baseline](2-baseline/README.md) | Reproduction of the published TaH+ 1.7B results on nine benchmarks (R2, three seeds), code-prompt analysis, run telemetry at 8192 tokens | Curated summary; R2 complete (8 of 9 benchmarks and the average reproduced with the TaH2 code prompt; GPQA-Diamond below the paper) |
| [Bandit router](3-bandit-router/README.md) | A learned second-pass decider for TaH+ 0.6B: training and offline result, export and parity, the decider threshold of the published configs (0.85), matched second-pass share in free generation, nine-benchmark comparison against the checkpoint decider (three seeds), fixed-depth baselines (always one / always two passes), when a second pass helps (per-token analysis), twelve-seed GSM8K comparison (R3) | Curated summary; offline token-loss gain (+0.46%) does not transfer to accuracy (nine-benchmark average -0.19 pp, no benchmark significant after Holm correction); one robust loss on MBPP+ with the harness prompt; switching the second pass off changes GSM8K/MATH500 accuracy by about 1 pp or less, on every token it collapses MATH500 to 2%; twelve-seed GSM8K comparison (R3): router minus decider +0.39 pp [-0.32, +1.07], no improvement claimed |
| [Second pass](4-second-pass/README.md) | Can a better second pass help TaH+ 0.6B: ceiling with second-pass tokens from TaH+ 1.7B, agreement with the 1.7B in free generation, adapter capacity and data scaling, distillation toward TaH+ 1.7B and Qwen3-8B (hesitation-word mechanism, restyled teacher), token-cap cost (16,384-token runs), on-policy retraining and sequence-level RL, discussion with the paper's ablation | Curated summary; a second pass as good as the 1.7B's would add about +5 to +7 pp (one seed); the trained second pass moves away from the 1.7B's choice more often than toward it, distilled adapters only neutralise that, the adapter memorises but does not generalise and more data adds about 1.3 pp of agreement; distillation does not change accuracy, with Qwen3-8B answers hit the token limit far more often (hesitation words), the cap costs about 1 pp; on-policy retraining and RL do not move accuracy |

The final ACL-format paper built from these chapters is in [`paper/`](paper/README.md) (numbers and tables generated from the chapter data; `flatten.py` writes a hand-editable copy for Overleaf).

[OUTLINE.md](OUTLINE.md) decides which chapter results the final report text uses and which are cut for length.

Regenerate the chapters on CPU:

```bash
python report/1-engine/analyze.py
python report/2-baseline/analyze.py
python report/3-bandit-router/analyze.py
python3 report/4-second-pass/analyze.py
```

GPU reproduction commands and runtime estimates are listed by
`bash report/1-engine/reproduce.sh`, `bash report/2-baseline/reproduce.sh` and
`bash report/3-bandit-router/reproduce.sh` and `bash report/4-second-pass/reproduce.sh`;
printing the plan runs no experiments.
