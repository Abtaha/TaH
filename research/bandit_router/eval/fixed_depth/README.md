# Fixed-depth baselines (always-1, always-2)

The TaH+ 0.6B checkpoint with the decider forced to one answer, so the benchmarks show what the second pass is worth
at all: **always-1** gives every token one pass (threshold 1.0: a probability is never above 1), **always-2** gives
every token a second pass (threshold -1.0: a probability is always above -1; `max_iter: 2` stops at two). Everything
else is `../paper085/eval_tah_085.yaml` and the same per-benchmark protocols as `../paper085/protocols/base/`, so
results pair problem by problem with the 0.85 decider and router runs: always-1 on GSM8K and MATH500, always-2 on
the first 100 MATH500 problems. Always-2 collapses (nearly every answer runs to the 8192-token limit) and needs two
KV entries per token, so at the default 64 resident requests it thrashed the KV pool (317 restarts in its first 86
answers, 56 min); its config keeps 8 requests resident, and the full 500 problems (over 5 h) were not run.

    script/tah/evaluation/run_protocol.py run --config protocols/always1/math500.yaml \
        --model_path models/TaH-plus-0.6B --backend tah_engine --seed 42 --output_root <out>
    script/tah/evaluation/run_protocol.py merge --output_root <out>
