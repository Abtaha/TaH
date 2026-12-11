# Long-cap check (GSM8K + MATH500 at 16,384 new tokens)

Same recipes as `paper085/` (base = checkpoint decider at threshold 0.85; router = bandit v2 at its calibrated
threshold) and `TaH-plus-0.6B-bandit-alt-q8/` (Qwen3-8B-teacher pair), with `max_new_tokens` raised from
4,096 (GSM8K) / 8,192 (MATH500) to 16,384. Question: how much of each decider's accuracy is lost to the cap,
i.e. does a pair whose answers are longer (alt-q8) win once length is not binding. Longer answers cost more
compute, so results are reported with mean generated tokens per answer.
