# Ceiling test protocols

`ceiling_eval.py` (see `../../ceiling.py`) runs the paper085 base protocols (`../paper085/protocols/base/`) with
every second-pass token sampled from TaH+ 1.7B (first pass). `agreement/` holds observe-mode protocols
(`ceiling_eval.py --observe`): generation is unchanged and the engine only records, at the tokens each
checkpoint's own decider sends to a second pass, how often its top token after pass 1 and after pass 1 + 2
equals TaH+ 1.7B's (`engine_run.ceiling` in the run's metrics JSON). First 400 GSM8K problems, seed 42.
