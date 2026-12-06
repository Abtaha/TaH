# Benchmarks at the authors' decider threshold (0.85)

The authors' published TaH+ 0.6B evaluation configs (`models/TaH-plus-0.6B/eval_results/*/*.yaml`, all nine
benchmarks) use decider threshold **0.85**; the repository's 0.6B recipe (`script/tah/recipes/qwen3_0.6/eval_tah.yaml`)
says 0.9. On MATH500 the authors' run has 4.5% of generated tokens with two passes and 38% of answers at the
8192-token limit (51.8%); ours at 0.9 has 1.0%, 46% and 45.0%. Their answers regraded with our grader give the
same 259/500, so the grader is not the difference.

- `eval_tah_085.yaml`: the 0.6B recipe with threshold 0.85 (checkpoint decider).
- `eval_tah_bandit_v2_085.yaml`: the same for the exported bandit v2 router (`models/TaH-plus-0.6B-bandit-v2`), with
  the bf16 threshold that matches the decider's two-pass share on its own generations
  (`calibrate_generation.py --base-config eval_tah_085.yaml`, 256 MoT validation questions).
- `protocols/{base,router}/<group>.yaml`: one protocol per group of `script/tah/recipes/qwen3_0.6/protocol_paper.yaml`
  and `protocol_paper_code_tah2.yaml` (prefix `tah2_`), same groups and settings, so decider and router results
  arrive benchmark by benchmark (run with `run_protocol.py run` + `merge`, seeds 42, 1234, 2024).
