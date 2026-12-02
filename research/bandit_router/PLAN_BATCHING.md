# Plan: batched collection with CUDA graphs

Goal: make `engine_run collect` faster by computing several problems per process at once (batching) and by replaying each per-token step as one CUDA graph. The collected data must be the same kind of data as today (same features, losses, frozen imitation histories, shard format, `merge`, training), only produced faster. Written December 2, 2026 for the agent implementing it.

Branch: `batching`, created by the user from `bandit-10k`. **Do not commit, create branches, reset or stash; the user commits.** Prefer additive changes (new modules) over editing existing code paths. Do not edit `tah/engine/` unless unavoidable; if you must, stop and explain why first (any edit there changes the engine test surface and every collection's `source_sha256`).

## Why

Measured on the RTX 3090 (`research/bandit_router/vm2/out/speedtest_nomps.jsonl`, `speedtest.jsonl`), 1,024-token cap, one problem per process:

| Setup | Total tokens/s |
| --- | ---: |
| 1 worker | 13.9 |
| 4 / 6 / 8 workers, no MPS | 54.3 / 55.1 / 54.8 (flat: processes are time-sliced on the GPU) |
| 4 workers with NVIDIA MPS | 62.8 (6 and 8: see `speedtest.jsonl`) |

Each worker computes one token of one problem per step, with ~two host synchronizations, hundreds of tiny kernel launches and one full CPU core busy in Python. The GPU is far from saturated (198 W of 420 W). Batching B problems per step makes each launch do B times the work for roughly the same CPU cost; a CUDA graph removes most of the remaining launch cost. Target: **at least 2× the best batch-1 configuration** on the same GPU.

## Read first

- `dev-guide/engine.md`: *Cache and attention APIs*, *Startup capture and memory sizing*, *External routing policies*.
- `research/bandit_router/engine.py`: `EnginePairs.step_device` (the per-token paired step being batched).
- `research/bandit_router/engine_run.py`: `collect` (loop, shards, settings/`collection.json`, progress), `verify`, `source_hashes`.
- `tah/engine/engine.py` `StepBucket` and `_decode`, `tah/engine/graphs.py` `DecodeGraphs`: the existing pattern for a graph-captured batched step (fixed-address buffers, `DecodeBucket(static_plan=True)`, rotary computed outside capture, one device-to-host transfer per step).
- `research/bandit_router/vm2/README.md`, `speedtest.sh`, `collect.sh`: how VM2 runs this.

## Design

### Batched paired step (new module `research/bandit_router/engine_batch.py`)

A class (e.g. `BatchedEnginePairs`) holding **B lanes**. A lane holds one problem or is idle. One step advances every active lane by one reference token:

1. Allocate, for every lane, the depth-1 slot (stream 0) **and** the depth-2 slot (stream 1) at its position, preferably with one `SlotPool.reserve` call. Pre-allocating the depth-2 slot is safe: a query at depth d only sees keys with `key_depth <= d`, so the depth-1 pass cannot see it. Allocate everything **before** `prepare`: allocation bumps the request revision and invalidates a prepared bucket.
2. Prepare two `DecodeBucket`s of size B: one with depth-1 rows, one with depth-2 rows.
3. Pass 1 for all lanes (`forward_cached`, depth 1), native decider, features (`core.features`), loss 1 per row (`F.cross_entropy(..., reduction='none')`).
4. Pass 2 for all lanes: soft top-k embedding exactly as in `step_device`, `forward_cached` at depth 2, loss 2 from `first.logits + second.logits` (keep the bf16 addition before `.float()`).
5. **One** host synchronization per step: the B imitation decisions. Then `pop_last` the depth-2 slot of every lane whose decision is STOP.

Requirements:

- Same arithmetic per row as `step_device`: same decider call, same feature layout, same loss definitions. Today's code syncs between the passes; the batched step computes pass 2 for every row unconditionally (it is always paired), so the sync moves to the end of the step.
- **Fixed B.** Every step runs exactly B rows. Idle lanes run on a small dummy request (see the warm-up caches in `DecodeGraphs.capture`) and their outputs are discarded. With fixed B, a row's result should depend only on its own problem, not on which problems share the batch ("lane independence", tested in Stage 2). That is what makes collection reproducible after a restart and checkable by `verify`.
- **Lane refill.** When a lane's problem ends: copy its features/losses to the CPU, write its shard exactly as `collect` does now (same `keep_rows`, rows, metadata, `atomic_save`), release its request, and admit the next unfinished problem of this worker's shard. A new problem's prompt prefill runs eagerly with `forward_chunk` in 128-token chunks, exactly as `EnginePairs.start`, while the other lanes wait.
- Pool capacity: B × 2 × (512 + `max_reference_tokens`), plus what the idle lanes need.
- `pool.audit()` must show no leaked slots after a run.

### CUDA graphs (same module, Stage 3)

Capture steps 3 and 4 (both passes, features, losses, decisions) as **one** graph per B, following `StepBucket` and `DecodeGraphs`:

- Fixed-address input buffers: token ids, targets, positions, depth-1 slots, depth-2 slots, rotary `(cos, sin)` (positions are the same for both passes, so one rotary). Output buffers: features `[B, 3074]`, losses `[B, 2]`, decisions `[B]`.
- Both buckets use `static_plan=True`. Allocation and `prepare` stay outside the graph, before every replay.
- Capture after a warm-up run, with a private memory pool. Fall back to eager if capture fails, and record which path ran.
- Per step, the host: allocates, prepares, copies inputs into the buffers, replays, reads the decisions (one sync), pops. Features and losses stay on the GPU until the problem ends.

### CLI and provenance (`engine_run.py`)

Keep the edit small: `collect` gets `--batch-size B` (default 1) and `--cuda-graphs` (default off).

- With `--batch-size 1` and no `--cuda-graphs`, run the existing code path unchanged. Its `collection.json` and shards must stay byte-for-byte what they are today apart from `source_sha256` (which changes with any code edit).
- Otherwise call the new module and record `collection_batch_size: B`, `collection_cuda_graphs: true|false` and an updated `host_sync` in the settings. `collect.sh` refuses to resume if `collection.json` differs, so KAIST and VM2 are forced to use the same B and graph setting.
- Add `engine_batch.py` to `source_hashes()` so provenance covers it.
- `verify`: for a batched collection, replay through the same batched step (same B, the problem alone in lane 0, other lanes idle) and require **exact** equality of features (at storage dtype), losses and histories. Keep the existing batch-1 replay for batch-1 collections.

## Stages and validation

Keep validation short. Take the time you need for clean code, but do not spend hours verifying: run each listed check once, add no checks beyond the ones listed here, and if a result is unclear or a check fails, report it with the numbers instead of investigating at length. GPU use for the whole plan: **at most about 2 hours**. Reason from the code before running anything on the GPU, and check `nvidia-smi` first: do not disturb other jobs on the card. End every stage with a short report to the user (what changed, test output, numbers, open questions) and wait for go-ahead.

**Stage 1: batched eager step and collection loop (CPU only).** Implement `engine_batch.py` (eager), the CLI flags and the lane scheduler. Add `research/bandit_router/test_batching.py`, using the tiny CPU fixture models the existing tests use (see `test_engine.py`):

- B=1 batched step equals `EnginePairs.step_device` exactly (features, losses, decision) over a few problems.
- Lane independence: the same problem in lane 0 gives identical outputs with different neighbours and with idle lanes.
- B=3 with problems of different lengths: every shard has the same histories as B=1 and features/losses within tolerance of B=1; each problem is collected exactly once; `pool.audit()` is clean; restarting skips finished problems.
- `--batch-size 1` path: unchanged settings keys.

Run these with the existing CPU suite (`test_scaleout.py`, `test_engine.py`, `test_core.py`, `tah/engine/tests/test_engine.py`); all must pass.

**Stage 2: GPU gate on the real model (~20 min GPU).** Use `models/TaH-plus-0.6B` and `research/bandit_router/vm2/speedtest_references.jsonl`, 1,024-token cap.

- G1, lane independence: collect 3 problems with B=8 twice, with different neighbouring problems. Shards must be **bit-identical**. If this fails, stop and report: reproducibility then needs another design (e.g. fixed lockstep groups), which is the user's decision.
- G2, deviation from batch 1: about 10 problems collected with B=8 versus the batch-1 code path. Report the maximum and mean absolute differences of features and of both losses, the number of imitation decisions that flipped, and the per-problem mean loss difference. Batched GEMMs reduce in a different order, so small differences are expected and are not a bug. Batched results are accepted as an equally valid bf16 rounding (decision of 2026-12-02). Stop and report if any of these fails (decision of 2026-12-02): (1) the pooled bias before the first flip of loss 1, loss 2 and the gap loss 1 − loss 2 (mean of the per-problem mean differences, with problem-level standard errors) is within 3 SE of zero. Problems, not tokens, are the independent units: tokens of one problem share their KV history, so a per-problem offset is expected noise. (2) The pooled gap bias is below 1% of the per-token standard deviation of the gap. (3) At most 0.3% of decisions flip. Report the per-token difference relative to the attention-kernel-only noise (`batching_validation/noise_floor_diagnostic.json`), but do not gate on it: that yardstick comes from short problems only. The first limits (0.1% flips, 1e-3 nats per-problem mean) and a later per-token, per-problem version were below the noise level; see *Results*.

**Stage 3: CUDA graphs (~20 min GPU).** Implement capture and replay.

- G3: graphs versus eager at the same B on 3 problems: **bit-identical** shards (same kernels, same order).
- A quick throughput check: one process, B=8, eager versus graphs, 3 minutes each.

**Stage 4: verify (~10 min GPU).** Batched-collection support in `verify`. G4: collect 3 problems with B=8 and graphs, then `engine_run verify --run-dir ... --references ...` passes.

**Stage 5: speed test and documentation (~45 min GPU).**

- New script `research/bandit_router/vm2/speedtest_batch.sh` (leave `speedtest.sh` unchanged): grid over B (e.g. 4, 8, 16), processes (e.g. 1, 2, 4) and graphs on, 3–5 minutes per setting, MPS on when more than one process. Write results to `out/speedtest_batch.jsonl`, with B and the graph setting included in every line. Check GPU memory at the planned production cap (2,048) before recommending a B.
- Recommend one configuration (B, processes, graphs) and give its tokens/s against the batch-1 numbers above.
- Update `dev-guide/engine.md` (*External routing policies* says "Collection is eager"; add the batched validation commands), `research/bandit_router/vm2/README.md` (speed test and collection options), and the status table in `research/bandit_router/PLAN_10K.md`.
- Fill in *Results* below.

## Results

(Filled in by the implementing agent: stage, what was checked, numbers, output paths.)

**Stage 1 (CPU, accepted 2026-12-02).** `engine_batch.py` (eager), `--batch-size`/`--cuda-graphs` flags (graphs not implemented yet), lane scheduler, `test_batching.py` (13 tests). CPU suite: 69 passed.

**Stage 2 (RTX 3090, 2026-12-02; about 3 minutes of GPU).** Reference: the 43 batch-1 shards of `vm2/out/speedtest/w8/run` (old code, same GPU), used from a scratch copy; settings int8, uniform keep 0.5, validation keep 0.25, cap 1,024. Summaries in `research/bandit_router/batching_validation/`.

| Check | Result | Verdict |
| --- | --- | --- |
| Refactor: new `collect --batch-size 1` vs old shards (problems 42 int8, 52 float16) | every shard key identical except `seconds` and `metadata.source_sha256` | passed |
| G1: B=8 eager, targets 3, 26, 42 with two different neighbour sets (different lanes, one run with lane refill) | shards bit-identical | passed |
| G2: B=8 eager vs batch 1, 8 problems, 2,638 tokens (problems 5 and 22 of the planned 10 missing: run interrupted) | 3 flips (0.11%; first flips at reference index 76, 254, 394 of problems 0, 25, 26); mean \|Δloss1\| 0.017, mean \|Δloss2\| 0.12 nats; max per-problem mean loss difference 0.054 nats (0.0047 before the first flip); feature max \|Δ\| 3.0, mean 0.030 | **stop criteria exceeded** |

The G2 differences look like bf16 rounding noise, not a batching error:

- Before the first flip, every per-problem mean loss difference is within about 1.5 standard errors of zero. Pooled: Δloss1 = +0.0024 ± 0.0013 and Δloss2 = −0.003 ± 0.005 nats over 1,516 tokens.
- The standard error of a per-problem mean is about 0.003 nats, above the 1e-3 limit.
- Loss differences come in bf16 logit steps (0.125, 0.25, …). Hidden-feature differences have a median of 3 bf16 ulps.
- The largest single-token differences (up to 12 nats on loss 2) sit on ill-conditioned tokens: loss 1 ≈ 0 with a large depth-2 loss, or a target of almost zero probability.

Noise-floor diagnostic (`noise_floor_diagnostic.json`, problems 3, 11, 42, 44, 52, no flips in any pair). The batched module with one lane changes only the attention plan (unsplit static instead of the dynamic plan); GEMM shapes stay as in batch 1.

| Pair | mean \|Δloss1\| | mean \|Δloss2\| | max per-problem mean Δloss | mean \|Δfeature\| |
| --- | ---: | ---: | ---: | ---: |
| old batch 1 vs one-lane batched (attention plan only) | 0.0086 | 0.056 | 0.013 | 0.021 |
| one-lane batched vs B=8 (GEMM shape only) | 0.0135 | 0.084 | 0.024 | 0.031 |
| old batch 1 vs B=8 | 0.0128 | 0.079 | 0.024 | 0.032 |

Changing only the attention kernel already exceeds the 1e-3 per-problem criterion. The criterion is below the rounding noise of any kernel change. Throughput seen in passing: B=8 eager, one process, 82.5 tokens/s.

Why the original G2 limits were wrong: the one-lane check changes only the attention kernel (static unsplit FlashInfer plan instead of the dynamic one; GEMMs as in batch 1). Against the old batch-1 data it already gives per-problem mean loss differences of up to 0.013 nats (limit 1e-3), with no flips. Any kernel change produces this noise; the limits measured the bf16 noise floor, not batching.

Decision (2026-12-02): batched results are an equally valid bf16 rounding; G2 accepted, criterion replaced by the noise-relative one above. One collection must use one batch size (enforced by `collection.json` and `merge`).

G2 bias check (`g2_bias.json`), B=8 minus batch 1 before the first flip, 1,516 tokens:

| Quantity | Pooled mean ± SE (nats) | z | Largest per-problem \|z\| |
| --- | ---: | ---: | ---: |
| loss 1 | +0.0024 ± 0.0013 | 1.82 | 1.30 |
| loss 2 | −0.0032 ± 0.0046 | −0.70 | 1.30 |
| gap (loss 1 − loss 2) | +0.0056 ± 0.0047 | 1.19 | 1.10 |

All within 3 SE: passed. Flips 0.11% ≤ 0.3%: passed. Per-token mean \|Δloss1\| 0.0128 vs 0.0086 attention-only (1.5×), \|Δloss2\| 0.079 vs 0.056 (1.4×): within 2×, passed.

**Stages 3–4 (2026-12-02; about 4 minutes of GPU).** The step is split into `_stage` (host: allocate, prepare both buckets, one asynchronous upload into a fixed `[6, B]` input buffer) and `_compute` (device: both passes, features, losses, storage into the per-lane buffers). Eager runs `_compute`; `--cuda-graphs` captures it once (warm-up on a side stream, private pool) and replays it. Default RoPE is computed inside the step, since `dynamic`/`longrope` are refused. If capture fails, the eager step is used and recorded: `step_path` in each shard and in the progress file. `verify` replays batched collections through the same step, each problem alone in lane 0, with exact equality. CPU suite: 72 passed.

| Check | Result | Verdict |
| --- | --- | --- |
| G3: B=8 graphs vs eager, same 12 problems (`g3_graphs_vs_eager.json`) | all shard tensors, rows and histories bit-identical (only the `step_path` label and the graphs setting differ); capture 0.7 s, 2 MiB private pool | passed |
| G4: `verify --run-dir` on the B=8 graphs collection, 3 problems (`g4_verify.json`) | 2,707 tokens, 1,346 feature rows, bit-exact | passed |
| G2 on the final code: B=8 graphs vs batch 1, 12 problems, 6,449 tokens (`g2_deviation_final.json`) | flips 0.19% (≤ 0.3%, passed). Bias before the first flip, pooled: loss 1 z 1.70, loss 2 z −2.37, gap z 2.78; per problem: problem 1 gap +0.0255 ± 0.0058 nats, **z 4.36**. Mean per-token \|Δ\| **2.15× (loss 1), 2.11× (loss 2)** the attention-only noise | **failed** (bias, ratio) |

Follow-up, CPU only:

- The final eager shards equal the Stage 2 eager shards, so the failure comes from the larger sample (four long problems added), not from the graph code.
- On the same five short problems as the noise check, the ratio is 1.48× / 1.40×. Before the first flip over all 12 problems it is 2.29× / 1.96×. The noise floor was measured on short problems only.
- Lag-1 autocorrelation of the per-token differences is about 0, so the standard errors are not inflated by correlation.
- Scale of the signal: the old per-token gap has mean −1.29 and std 2.94 nats. The pooled gap bias is 0.3% of that std; problem 1's bias is 0.9%.
- PyTorch allows bf16 reduced-precision reductions in cuBLAS (default `True`), a plausible source of a shape-dependent bias.

Decision (2026-12-02): G2 passes under a problem-level criterion (see Stage 2 above). Per-token standard errors treat the tokens of one problem as independent, but they share their KV history, so one problem can carry a small constant offset (problem 1) that is noise at the level of problems. Re-evaluated in `g2_deviation_final.json`:

| Pooled over 12 problems, before the first flip | Mean ± problem-level SE (nats) | z |
| --- | ---: | ---: |
| loss 1 | +0.0014 ± 0.0009 | 1.52 |
| loss 2 | −0.0027 ± 0.0034 | −0.79 |
| gap (loss 1 − loss 2) | +0.0041 ± 0.0036 | 1.14 |

The gap bias is 0.14% of the gap's per-token std (2.94 nats; limit 1%) and flips are 0.19% (limit 0.3%): passed. Per-token difference relative to the attention-only noise (reported, not gated): 2.15× (loss 1), 2.11× (loss 2), 1.35× (features).

Why a small constant gap bias is harmless: the router is trained on the gap between the two actions' losses minus a continuation penalty λ. A constant shift δ of the gap is the same as training with penalty λ − δ. The λ sweep and the budget-matched thresholds pick the operating point on held-out data, so they absorb a shift of a few thousandths of a nat (λ values in the sweep differ by far more).

**Stage 5: speed (2026-12-02, RTX 3090; `stage5_speed.json`).** `vm2/speedtest_batch.sh`, CUDA graphs, one process unless noted. Tokens/s are measured in steady state (at the last finished problem while every lane still had work). Caps 2,048 and 4,096 use the first 100 problems whose solutions reach the cap (mean 1,575 / 2,558 tokens), so the lengths are realistic.

| Cap | Setting | Tokens/s | Lanes busy | GPU memory (peak) | Power (mean) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,024 | B=4 | 190.6 | | 3.8 GB | |
| 1,024 | B=8 | 360.5 | | 5.2 GB | |
| 1,024 | B=16 | 609.5 | | 7.9 GB | |
| 1,024 | B=32 | 1,032 | | 13.5 GB | |
| 1,024 | B=16 × 2 processes (MPS) | 997 | | 15.6 GB | |
| 2,048 | B=32 | 969.8 | | 20.7 GB | 225 W |
| 4,096 | B=18, every lane sized for the cap | 592.4 | | 21.1 GB | 243 W |
| 4,096 | **B=32, shared 20 GiB pool** | **856.6** | 98% | 23.8 GB | 245 W |
| 4,096 | B=40, shared 19.5 GiB pool | 845.5 | 78% | 23.5 GB | 251 W |

Batch-1 reference on the same GPU: 13.9 tokens/s for one worker, 62.8 for the best multi-worker setting (4 workers with MPS). Eager B=8: 82.5 tokens/s; graphs make B=8 4.4× faster. Two processes of B=16 are no faster than one of B=32, so one process is enough.

Where the time goes: a step costs about 20 ms of fixed latency plus 0.3–0.4 ms per lane. At B=32 the GPU moves about 200 GB/s and does about 2.5 TFLOPS, far below the 3090's 936 GB/s and tens of bf16 tensor TFLOPS. The power draw (225–250 W of 350 W) points the same way: neither bandwidth- nor compute-bound, but latency-bound (many small kernels per step, each too small to fill the GPU). Larger B therefore keeps helping until memory runs out.

**Shared KV pool (optimization #1, `--kv-pool-gb`).** Without it every lane reserves 2 × (512 + cap) KV slots (114,688 bytes each for this model; about 1.03 GiB per lane at cap 4,096), so at most **B=20** fits on 24 GB (B=18 measured). With it, lanes share one pool of the given size. A problem is admitted only if 2 × (its prompt + reference length) slots are free: this bounds what both depth streams can use, so a running problem can never run out of slots. Problems are admitted in queue order; when the next one does not fit, it waits for a lane to finish. A problem too large for the empty pool is an error. Slot numbers do not affect results, so the pool size is not a collection setting (`collection.json` is unchanged).

- Largest useful B at cap 4,096 with the pool: **32** (20 GiB pool, 98% of lanes busy). B=40 fits in memory but the pool limits it to about 31 problems in flight (78% of lanes), and it is no faster.
- G1 with the pool (`g1_shared_pool.json`): B=32 graphs, cap 4,096, targets 3, 11, 42 with different neighbours, once with a 4 GiB pool and once with a 0.4 GiB pool where admission had to wait (mean 1.9 lanes busy). Shards bit-identical: **passed**.
- G4 with the pool (`g4_verify_shared_pool.json`): `verify` on problems 0–2 of the B=32 collection: 2,707 tokens, 1,346 feature rows, bit-exact: **passed**.

**Recommendation.** Cap 4,096: one process per GPU, `--batch-size 32 --cuda-graphs --kv-pool-gb 20` on a 24 GB card: **857 tokens/s**, 13.6× the best batch-1 setting (62.8) and 62× a single batch-1 worker. KAIST's L40S-24Q is a 24 GB vGPU profile, so the same B=32 is the starting point there, with a pool of 20 GiB or slightly less if the vGPU reports less free memory (the 3090 peaked at 23.8 of 24 GB). Its rate is not measured yet; check with `vm2/speedtest_batch.sh` before using it; whichever B is chosen, every machine of one collection must use it (`collection.json` enforces it). CPU suite (`test_batching.py`, `test_scaleout.py`, `test_engine.py`, `test_core.py`, `tah/engine/tests/test_engine.py`): 73 passed.

## Agent prompts

Paste one prompt per stage. Each assumes the agent works in the repository root on branch `batching`.

**Stage 1**

> Read `AGENTS.md`, then `research/bandit_router/PLAN_BATCHING.md` and the files it lists under *Read first*. Do **Stage 1 only**: the batched eager paired step in a new module `research/bandit_router/engine_batch.py`, the `--batch-size`/`--cuda-graphs` flags on `engine_run collect` (graphs may raise "not implemented yet" for now), the lane scheduler, and the CPU tests in `research/bandit_router/test_batching.py`. Do not use the GPU in this stage. Do not commit, branch, reset or stash. Do not edit `tah/engine/`; if you think you must, stop and explain. When done, run the CPU suites named in the plan and report: files changed, design decisions you made where the plan was open, and test output. Then stop and wait.

**Stage 2**

> Continue `research/bandit_router/PLAN_BATCHING.md`, **Stage 2 only** (GPU gate G1 and G2). Before using the GPU, check `nvidia-smi` and do not disturb other jobs. Budget: about 20 minutes of GPU time; reason from the code first, and do not rerun things to "see what happens". Keep outputs in a scratch directory outside the repository, or under `research/bandit_router/batching_validation/` only for the small JSON summaries. Report the G1 verdict and the G2 numbers in a short table, and write them into the plan's *Results* section. If G1 fails or G2 exceeds the stop criteria, stop and report options; do not change the design on your own. Do not commit.

**Stage 3**

> Continue `research/bandit_router/PLAN_BATCHING.md`, **Stage 3 only**: CUDA graph capture and replay for the batched step, following `StepBucket`/`DecodeGraphs` in `tah/engine/`. Run G3 (graphs vs eager, bit-identical on 3 problems) and the short eager-vs-graphs throughput check. About 20 minutes of GPU; check `nvidia-smi` first. Add CPU-side tests where possible (e.g. buffer/shape contracts, fallback to eager). Report results, update *Results*, stop. Do not commit.

**Stage 4**

> Continue `research/bandit_router/PLAN_BATCHING.md`, **Stage 4 only**: `engine_run verify` support for batched collections (exact replay through the batched step, problem alone in lane 0), keeping the batch-1 verify path unchanged. Run G4. About 10 minutes of GPU. Report, update *Results*, stop. Do not commit.

**Stage 5**

> Continue `research/bandit_router/PLAN_BATCHING.md`, **Stage 5 only**: write `research/bandit_router/vm2/speedtest_batch.sh` (do not change `speedtest.sh`), run the grid (at most about 45 minutes of GPU; use MPS for multi-process settings: `nvidia-cuda-mps-control -d` if not running), check memory at the 2,048-token cap, recommend one configuration with its tokens/s against the batch-1 numbers in the plan, and update the documentation the plan lists. Run the full CPU test suite at the end. Report and stop. Do not commit; list the files that should be committed and any scratch files that should not.
