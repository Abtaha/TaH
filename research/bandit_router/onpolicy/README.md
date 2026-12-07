# On-policy distillation of the router

The v2 router learned from teacher-forced MoT reference solutions, text the 0.6B model does not write itself
(off-policy). One on-policy round (DAgger-style) retrains it on states it visits in its own generations:

1. `generate_onpolicy.py`: the exported router (`models/TaH-plus-0.6B-bandit-v2` at its evaluation
   threshold) answers 4,000 train-split MoT questions; the answers become `references.jsonl`.
2. `teacher.py` (TaH+ 1.7B top-20) and `engine_run collect` on those answers, with the router itself as
   the decision history (`--model` = router, `--imitation-threshold` = its threshold).
3. `pack_v2`, then `train_v2` warm-started from the router (decider-shaped, teacher reward, logistic
   objective, penalty 0.2 as selected for v2), checkpoint chosen by validation teacher NLL
   (`--select teacher`). The reference text here is the starting router's own sample: its NLL rises
   with any change of decisions, so selection by reference NLL returns the starting weights unchanged
   (round 1 did exactly that before the option existed).
4. `export_decider` (held-out: the off-policy test pack) and `calibrate_generation` (the router's two-pass
   share in free generation matched to the checkpoint decider at 0.85).

All of it: `bash research/bandit_router/onpolicy/run_onpolicy.sh OUT` (resumable; settings at the top).

## Benchmarks on a second machine

An exported router is three small files (`iter_decider.bin`, `tah_config.json`, `export.json`); everything
else links to the base checkpoint. They are committed under `checkpoints/NAME/` with `sha256.txt`, with
the eval config and protocols under `../eval/NAME/`. On a machine set up with `../vm2/setup.sh`:

```bash
git pull
bash research/bandit_router/onpolicy/eval_vm2.sh NAME OUT          # GSM8K + MATH500, seeds 42 1234 2024
```

It rebuilds `models/NAME`, checks the hashes, runs every benchmark × seed (resumable, retried) and packs
the merged outputs into `OUT/results_NAME.tgz` (send that and `OUT/chain.log` back).
