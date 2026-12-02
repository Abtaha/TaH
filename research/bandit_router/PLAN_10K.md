# Plan: bandit router on 10K MoT math problems

Working plan for scaling the engine-backed bandit router from 500 to 10,000 MoT math problems, as of December 2, 2026. Times marked *estimated* are not yet measured.

**Main path (decided December 2): one machine, VM2 (RTX 3090, 24 GB; 8 cores / 16 threads; 32 GB RAM), no KAIST.** Cap 4,096, 10,000 problems, seed 42; float16 features, uniform 1 in 8 training tokens and 1 in 4 validation tokens (~3.5M rows, ~22 GB cache); batched collection (`--batch-size 32 --cuda-graphs --kv-pool-gb 20`, one process); training with `--low-memory` and 8 threads. Commands: [Example commands](#example-commands-single-machine-cap-4096). Collecting on two machines stays possible and is optional ([below](#optional-two-machines)).

Branch: `bandit-10k` (based on `bandit-500`). Previous result: [math500_engine_20261201/RESULTS.md](math500_engine_20261201/RESULTS.md).

## Status

| Phase | Status |
| --- | --- |
| 0. Rerun the 500-problem engine experiment | Done: [RESULTS.md](math500_engine_20261201/RESULTS.md). Bandit 0.6600 vs imitation 0.6620 validation NLL (−0.30%), not separated from zero. |
| 1. Measure MoT math solution lengths | Done: `/root/phase1_lengths/` on the KAIST server. |
| 2a. Token-sampling study | Done: [sampling_study_20261201/](sampling_study_20261201/) (summary below). |
| 2b. Code for sharding, sampling, merge and low-memory training | Done on this branch, tested (below). Not yet committed. |
| 2c. KAIST cleanup | Command list prepared; waiting for approval. |
| 2d. VM2 kit (no shared access needed) | Done: [vm2/](vm2/), rehearsed on KAIST. Used for the single-machine run. |
| 3. Speed test | KAIST done: 6 workers, 54.9 tokens/s. VM2: `vm2/speedtest.sh`. |
| 3b. Batched collection | Done: [PLAN_BATCHING.md](PLAN_BATCHING.md). RTX 3090, cap 4096: one process, `--batch-size 32 --cuda-graphs --kv-pool-gb 20`, 857 tokens/s (13.6x the best batch-1 setting). L40S not yet measured. |
| 4. Collection on VM2 (one batched process; KAIST optional) | – |
| 5. Merge, training and generation checks on VM2 (`experiment.py`) | – |
| 6. Benchmark on VM2 | – (needs the bandit router in the evaluation harness) |

## Measured speed on KAIST (December 2)

Several collector workers on the one L40S, 10 minutes per setting, Phase 0 problems (`/root/speedtest_20261202/results.jsonl`):

| Workers | Total tokens/s | Per worker | GPU memory |
| ---: | ---: | ---: | ---: |
| 1 | 10.6 | 10.6 | 2.7 GB |
| 2 | 21.4 | 10.7 | 5.3 GB |
| 4 | 42.0 | 10.5 | 10.5 GB |
| **6** | **54.9** | 9.2 | 16.0 GB |
| 8 | 54.9 | 6.9 | 21.1 GB |

Use **6 workers** per L40S: 5.2x one worker; 8 adds nothing. Collection time with this rate (cap 2048 solutions are longer than these test problems, so treat as slightly optimistic):

| | Cap 2048 (15.3M tokens) | Cap 4096 (25.6M tokens) |
| --- | ---: | ---: |
| KAIST only (55 tok/s) | ~3.2 days | ~5.4 days |
| KAIST + VM2, if the 3090 reaches 45–55 tok/s | ~1.6–1.8 days | ~2.7–3.0 days |

VM2's own rate comes from `vm2/speedtest.sh`.

Batched collection (December 2, [PLAN_BATCHING.md](PLAN_BATCHING.md)) replaces the table above: on the RTX 3090 at cap 4096 one process with B=32, CUDA graphs and a 20 GiB shared KV pool computes 857 tokens/s, so cap 4096 (25.6M tokens) takes about **8.3 hours** on the 3090 alone. The L40S rate with batching still needs `vm2/speedtest_batch.sh`.

## Working with VM2 without shared access

Only a friend can reach VM2, and VM2 cannot reach KAIST. Each machine collects its own share and keeps its shards; data crosses once, at the end, through any shared storage. Everything VM2 needs is in [`vm2/`](vm2/), with a step-by-step [runbook](vm2/README.md) for the person operating it:

- `setup.sh`: system checks, `.venv-tah` from `requirements-lock.txt` (the exact KAIST package versions, torch `2.6.0+cu124`), checkpoint download from Hugging Face (`nics-efc/TaH-plus-0.6B` at revision `4146573047b263eb7f922f539fed4d5f471ab766`) checked against `checkpoint_sha256.json`, CPU and GPU tests, and a 3-problem cross-machine check; sends back `setup_report.tgz`.
- `speedtest.sh`: the same 1/2/4/6/8-worker test.
- `collect.sh`: starts or resumes VM2's workers; requires `references.jsonl` and `collection.json` from KAIST, so any difference in code, versions, checkpoint or options stops it immediately.
- `status.sh`: progress lines to send back. `pack.sh`: tar of VM2's shards plus SHA-256 list.
- `crosscheck_compare.py` (run on KAIST): compares VM2's 3-problem check with Phase 0, up to the first point where the imitation histories differ.

Rehearsed end to end on KAIST with two simulated machines (3 problems): start, status, pack, transfer with hash check, merge, comparison. The merged data was identical to Phase 0.

Fixes made for this:

- **Checkpoint fingerprint.** It used to hash every `.json` in the model folder, including Hugging Face's download cache and old evaluation outputs, so a fresh download elsewhere would not match, and it did not hash `iter_decider.bin` (the decider weights). It now hashes exactly the 15 files that define the model (weights, LoRA, decider, configs, tokenizer).
- **Model path.** Settings store only the checkpoint folder name; the file hashes identify the checkpoint. `verify` and `generate` take `--model`.
- **Row storage.** Merged caches store per-row details as columns (problem number, positions, token IDs, depth, 32-byte history hash) instead of one Python dict per row, which would have needed ~3–4 GB of RAM at 6.9M rows. Old caches (Phase 0) still read correctly; rerunning Phase 0's audit with the new code gave an identical `audit.json`.

## Data: why the cap must rise

MoT math/train has 93,733 solutions; 92,143 pass the selection rules (dedup, benchmark screen, final answer, prompt ≤512 tokens). The median solution is 4,793 tokens.

| Reference cap | Eligible problems | Mean tokens | Tokens for a random 10K |
| ---: | ---: | ---: | ---: |
| 1024 (used so far) | 1,212 | 801 | not enough problems |
| **2048** | 12,122 | 1,525 | **15.3M** |
| 4096 | 38,779 | 2,561 | 25.6M |
| 8192 | 70,362 | 4,054 | 40.5M |

Cap 2048 is the smallest cap with 10K problems; it still selects shorter-than-typical solutions. Cap 4096 covers about 42% of the dataset.

## What collection does, and why it is slow

For every token of every reference solution, the collector runs the frozen TaH-plus-0.6B twice (STOP = depth 1, CONTINUE = depth 2), saves the router features (hidden states of layers 1, 14 and 28, plus entropy and max probability: 3,074 float16 values, about 6 KB) and both losses, and commits only the native imitation decision to the history. Each token depends on the previous token's decision, so tokens are processed in order.

One worker processes one problem and one token at a time, eagerly. It is limited by Python kernel-launch overhead: about **10.5 tokens/s** on the L40S, with the GPU about 17% busy. Removing per-token GPU waits did not speed up a single worker (measured), so the speedup has to come from running several workers per GPU, or several problems per process: batched collection ([PLAN_BATCHING.md](PLAN_BATCHING.md)) computes 32 problems per step and replays each step as one CUDA graph (857 tokens/s on the 3090 at cap 4096).

## Two-VM collection (optional)

The main path uses only VM2. This section is the design for adding KAIST as a second collector.


- KAIST: L40S-24Q (24 GB), 29 GB RAM, small disk.
- VM2: RTX 3090 (24 GB), 32 GB RAM, plenty of disk.

1. Select the 10K problems once (seed 42) on KAIST. Copy that exact `references.jsonl` and the checkpoint to VM2.
2. Run several collector workers per VM. Worker *k* of *W* handles every problem whose index satisfies `index % W == k`, so every problem belongs to exactly one worker. A faster VM gets more workers.
3. Each finished problem is saved as one shard file. A crashed worker restarted with the same `--shard` skips finished problems.
4. An hourly sync copies KAIST's new shards to VM2, checks their hashes, and only then deletes them on KAIST, so KAIST's disk never fills.
5. When every worker is done, VM2 holds all 10,000 shards. `engine_run merge` checks that none is missing or mismatched and builds `cache.pt`.
6. Each VM runs `engine_run verify --shard` on a few of its own problems (replay is bit-exact only on the GPU type that collected them).

Both VMs must use the same commit, torch `2.6.0+cu124`, FlashInfer 0.2.5, Triton 3.2.0, the same checkpoint (sha256 as in `collection.json`) and the same `--model` path; otherwise `merge` rejects the shards. The 3090 and the L40S will not produce bit-identical numbers; each problem is internally consistent because it is collected entirely on one machine.

## Token-sampling study (Phase 0 data)

Question: does saving only a fraction of each problem's tokens hurt the router? All variants were trained on Phase 0's 450 training problems with the `train_sweep.py` protocol and evaluated on the same full validation set (50 problems, 40,820 tokens). Imitation: 0.662003. Lower is better.

| Training data | Rows | Problems | Seeds | Mean validation NLL | vs imitation |
| --- | ---: | ---: | ---: | ---: | ---: |
| **All tokens** | 361K | 450 | 3 | **0.660751** | **−0.19%, better in 3/3** |
| All tokens, ½ the problems | 182K | 225 | 3 | 0.661559 | −0.07% |
| Uniform 1 in 4 tokens | 90K | 450 | 3 | 0.662185 | +0.03% |
| All tokens, ¼ the problems | 89K | 112 | 3 | 0.662134 | +0.02% |
| Uniform 1 in 8 tokens | 45K | 450 | 3 | 0.662769 | +0.12% |
| All tokens, ⅛ the problems | 44K | 56 | 3 | 0.663286 | +0.19% |
| Smart 1 in 8 (importance-weighted) | 45K | 450 | 3 | 0.665287 | +0.50% |
| Uniform 1 in 16 tokens | 23K | 450 | 3 | 0.664838 | +0.43% |

- The router keeps improving with more rows (23K → 361K) and has not levelled off.
- At the same number of rows, sampling tokens costs about the same as dropping whole problems. **The total number of rows is what matters.**
- Smart sampling (keep all large-gap and imitation-continue tokens, weight the rest) is worse than uniform sampling; its weights make training noisy. Dropped.
- On 450 problems, 1 in 4 ties with imitation because it has only 90K rows. In the 10K run, 1 in 4 at cap 2048 gives about 3.4M training rows, roughly 10x Phase 0's full run. That is an extrapolation: the 10K data has longer solutions, and the curve may level off.
- Seed-to-seed spread for the same setting is about 0.001, larger than some differences above.

## 8-bit storage test (Phase 0 data)

Question: can training features be stored in 8 bits instead of float16 (half the disk and RAM)? All tokens, 3 training seeds each. Only the training features are quantized (scale per row and per layer block; entropy and max probability kept in float16); validation stays float16, as the live router sees full-precision features.

| Training feature format | Relative RMS error | Seeds 1 / 2 / 42 | Mean validation NLL | vs imitation |
| --- | ---: | --- | ---: | ---: |
| float16 (today) | – | 0.661275 / 0.660975 / 0.660002 | 0.660751 | −0.19%, 3/3 |
| **int8** | 3.3% | 0.661417 / 0.659713 / 0.659774 | **0.660301** | −0.26%, 3/3 |
| fp8 e4m3 | 2.3% | 0.660680 / 0.661366 / 0.660155 | 0.660734 | −0.19%, 3/3 |

Both 8-bit formats match float16 within the seed spread (about ±0.001); every run selected λ 0.2. **8-bit storage does not hurt the router** at this scale. int8's slightly lower mean is noise, not an improvement.

Consequence: with 8-bit training features, the same ~24 GB of RAM holds **1 in 2 tokens** instead of 1 in 4, about twice the training rows (~6.9M at cap 2048), with the existing in-RAM training.

**Implemented (December 2):** `engine_run collect --feature-storage int8` stores training rows as int8 with a float32 scale per row and per layer (the tested scheme), keeps entropy and max probability in float16, and keeps validation problems in float16. `merge` builds a schema-3 cache (`features` for float16 rows, `features_q`/`feature_scales`/`features_tail` for int8 rows, `row_quantized`/`row_slot` to locate each row). `core.FeatureStore` returns float16 rows for either schema; `train_sweep --low-memory` and `audit_results` read through it (int8 caches require `--low-memory`; `experiment.py --feature-storage int8` adds it). `verify` re-quantizes the replayed features and compares the int8 values and scales exactly.

Checks: CPU tests 54 passed, 1 skipped, including a test that stored values equal the tested int8 scheme bit for bit, and an int8 run through sharded collection, merge, verify, training and audit. On the L40S with Phase 0's first 3 problems (2 training, 1 validation): every row equals the Phase 0 float16 row (validation) or its int8 round trip (training) exactly; losses are identical; GPU replay passed for all 2,707 rows; int8 training rows take 50% of their float16 size.

## What "1 in 4" means

Every token is still computed (collection time is unchanged). For each problem, a seeded random 25% of its tokens get their features saved, and all tokens' losses are saved (8 bytes each). Uniform sampling keeps an unbiased sample of the same training objective. Validation problems can be sampled the same way (`--validation-keep-rate`) and stay unbiased.

## Code on this branch

- `engine_run.py collect --shard k/n`: split the problem list across workers and machines; per-shard progress files.
- `engine_run.py collect --keep-mode uniform --keep-rate r --validation-keep-rate r`: token sampling; all tokens' losses are always saved. (`smart` exists but is not recommended.)
- `engine_run.py merge`: combine shards from any number of workers with a preallocated matrix; refuses missing or mismatched shards.
- `engine_run.py verify --shard k/n [--run-dir … --references …]`: replay check per machine, directly from shards.
- `engine.py`: `EnginePairs.step_device`, one host synchronization per token; features copied once per problem.
- `train_sweep.py --low-memory`: float16 features gathered by index, no copies; supports row weights.
- `audit_results.py`: no float32 copy of the features.
- `experiment.py`: passes the options through; `--prepare-only`, `--skip-verify`, `--low-memory-training`; `--batch-size`, `--cuda-graphs`, `--kv-pool-gb` (to collect), `--train-threads` (to `train_sweep --threads`, default 4), `--generation-max-tokens` (final generation checks, default 512). Options at their defaults are left out of `experiment.json`, so earlier runs still match.
- `engine_batch.py` (`collect --batch-size --cuda-graphs --kv-pool-gb`): batched collection, see [PLAN_BATCHING.md](PLAN_BATCHING.md). `verify` (from shards or from `cache.pt`) replays batched collections through the same batched step.
- `vm2/collect.sh`: needs `collection.json` from another machine only when other machines own some of the workers; `vm2/status.sh` also shows batch size, step path and lane occupancy.
- `sampling_study.py`, `test_scaleout.py`, `test_batching.py`, `test_experiment.py`: the study above and tests for all of this.

Checks:

- CPU tests: `test_scaleout.py`, `test_engine.py`, `test_core.py`, `tah/engine/tests/test_engine.py`: 51 passed, 1 skipped (pre-existing skip).
- Real GPU: the new collector reproduced Phase 0's first 3 problems bit for bit (2,707 rows: features, losses, rows, histories).

## Storage and memory (cap 4096)

A saved row is 3,074 float16 values (6,148 bytes). Cap 4096 has about 25.6M tokens for 10K problems; 10% of the problems are validation problems (`--validation-fraction 0.1`, the default).

| Option (float16) | Rows saved | Shards | + `cache.pt` (peak disk) | RAM for training (32 GB machine) |
| --- | ---: | ---: | ---: | --- |
| Every token | ~25.6M | ~160 GB | ~315 GB | does not fit: needs disk-reading training |
| Uniform 1 in 4 (validation also 1 in 4) | ~6.4M | ~40 GB | ~80 GB | ~40 GB: **does not fit** |
| **Uniform 1 in 8, validation 1 in 4 (main path)** | **~3.5M** | **~22 GB** | **~45 GB** | **~22 GB cache + ~2 GB: fits with `--low-memory`** |
| Uniform 1 in 8 (validation also 1 in 8) | ~3.2M | ~20 GB | ~40 GB | ~20 GB |

All tokens' losses are always saved (8 bytes per token, ~0.2 GB). Shards are the per-problem files written during collection; `cache.pt` is the merged copy that verify, training and audit load (each loads it whole: `torch.load` without memory mapping, one stage at a time). The merge at the end of a one-process collection also builds the ~22 GB matrix while the collector process still holds its CUDA context, so expect ~25 GB of RAM in use for a short time; keep other large programs closed. The shards can be deleted once `cache.pt` is verified, or kept to rebuild it. For comparison, the whole 0.6B checkpoint is 1.3 GB.

## Time estimates (single machine, cap 4096)

| Stage | Time |
| --- | ---: |
| Setup, `vm2/setup.sh` | ~30–60 min |
| References: `prepare_math.py` on VM2, or copy from KAIST | slow connection: possibly hours (see below); copy: minutes |
| **Collection** (857 tokens/s measured on 100 cap-4096 problems; problem starts and the final tail lower the run average) | **~8.5–9.5 h** |
| Merge into `cache.pt` (automatic at the end; two passes over 22 GB of shards) | ~15–30 min, *estimated* |
| History replay of 3 problems (`verify --cache`, loads the 22 GB cache) | ~5 min, *estimated* |
| Training sweep, 5 penalties, ~3.5M rows, CPU, `--low-memory`, 8 threads | ~2–3 h, *estimated* (Phase 0: 361K rows in 11 min with 4 threads) |
| Audit + 2 generation checks of up to 4,096 tokens | ~15–20 min, *estimated* |
| **Total after references** | **~12–14 h** |

References: `prepare_math.py` streams the MoT math split (`open-r1/Mixture-of-Thoughts`, `math`, `train`) from Hugging Face, shuffles it and tokenizes every solution until 10,000 eligible ones are found. At cap 4096 about 42% are eligible, so it reads roughly 24K long solutions (several hundred MB of text, more with streaming overhead). On the slow connection at VM2 this can take hours, and each attempt starts from the beginning. It also takes the dataset's latest revision, which the manifest records. **Alternative:** run the same `--prepare-only` command on KAIST (fast connection) and copy `references.jsonl` and `references.manifest.json` into the run directory on VM2; `experiment.py` then skips preparation and only checks the manifest (problem count and cap).

## Example commands (single machine, cap 4096)

**Pipeline script (recommended):** `bash research/bandit_router/vm2/run_10k.sh start <run>` runs steps 1, 2 and 4 below in order, in the background, with the options of this section as its defaults; `run_10k.sh status <run>` shows progress and the time left. Add `--shards-dir /other/disk/shards` to keep the shards on another disk. It checks disk, RAM and the GPU first, and resumes when started again. Tested end to end on KAIST (24 problems, cap 1,024, B=8, shards on a linked folder): problem list, batched collection (336 tokens/s on the L40S at B=8), merge, bit-exact replay of 3 problems, training, audit and generation checks. Details: [vm2/README.md](vm2/README.md), section 4. The individual commands follow.

All commands run from the repository root on VM2 after `bash research/bandit_router/vm2/setup.sh` (environment, checkpoint in `models/TaH-plus-0.6B`, tests). The run directory below is `research/bandit_router/math10k_engine_20261202`; any new name works. **Both `experiment.py` commands must carry exactly the same options** (everything except `--prepare-only`), because `experiment.json` is written by the first and checked by the second.

GPU environment (FlashInfer compiles kernels on first use), in every new shell:

```bash
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.6
```

1. References (10,000 problems, cap 4096, seed 42). On VM2, or on KAIST and then copy `references.jsonl` and `references.manifest.json` into `research/bandit_router/math10k_engine_20261202/`:

```bash
.venv-tah/bin/python -u -m research.bandit_router.experiment --backend engine \
  --output-dir research/bandit_router/math10k_engine_20261202 \
  --model models/TaH-plus-0.6B --seed 42 --count 10000 --max-reference-tokens 4096 \
  --keep-mode uniform --keep-rate 0.125 --validation-keep-rate 0.25 --low-memory-training \
  --batch-size 32 --cuda-graphs --kv-pool-gb 20 --train-threads 8 --generation-max-tokens 4096 \
  --prepare-only
```

If the references were copied, still run this command on VM2: it skips preparation, checks the manifest and writes `experiment.json`.

2. Collection: one batched process in the background (closing the SSH session is fine; run the same command again after a restart, finished problems are skipped). When every problem is done, the worker merges the shards into `cache.pt` itself.

```bash
bash research/bandit_router/vm2/collect.sh research/bandit_router/math10k_engine_20261202 1 "0" \
  --max-reference-tokens 4096 --keep-mode uniform --keep-rate 0.125 --validation-keep-rate 0.25 \
  --batch-size 32 --cuda-graphs --kv-pool-gb 20
```

`collect.sh` adds `--references <run>/references.jsonl --output-dir <run> --model models/TaH-plus-0.6B --seed 42 --shard 0/1`; the feature storage is float16 (the default). Progress (batch size, step path `graph`, lanes busy, tokens/s; `FINISHED` when `cache.pt` is written):

```bash
bash research/bandit_router/vm2/status.sh research/bandit_router/math10k_engine_20261202 1 "0"
```

3. Merge (only if the worker stopped after the last problem but before writing `cache.pt`; otherwise skip):

```bash
.venv-tah/bin/python -u -m research.bandit_router.engine_run merge \
  --references research/bandit_router/math10k_engine_20261202/references.jsonl \
  --output-dir research/bandit_router/math10k_engine_20261202
```

4. History replay, training, audit and generation checks, in the background. With `cache.pt` present, `experiment.py` skips collection, replays 3 problems through the batched step on the GPU (`engine_run verify --cache`), trains the five-penalty sweep on the CPU with `--low-memory` and 8 threads, audits the selected router, and runs the imitation and bandit generation checks with up to 4,096 new tokens:

```bash
setsid nohup .venv-tah/bin/python -u -m research.bandit_router.experiment --backend engine \
  --output-dir research/bandit_router/math10k_engine_20261202 \
  --model models/TaH-plus-0.6B --seed 42 --count 10000 --max-reference-tokens 4096 \
  --keep-mode uniform --keep-rate 0.125 --validation-keep-rate 0.25 --low-memory-training \
  --batch-size 32 --cuda-graphs --kv-pool-gb 20 --train-threads 8 --generation-max-tokens 4096 \
  > research/bandit_router/math10k_engine_20261202/logs/experiment.log 2>&1 < /dev/null &
```

Progress: `research/bandit_router/math10k_engine_20261202/status.json`. Results: `training/summary.json`, `training/selected_router.pt`, `training/audit.json`, `generation_imitation.json`, `generation_bandit.json`, `cache.verification.json`. If it stops, run the same command again: finished stages and penalties are reused.

## Optional: two machines

To add KAIST's L40S-24Q (24 GB vGPU) as a second collector, follow the [VM2 runbook](vm2/README.md):

- Both machines use the same commit, checkpoint, `references.jsonl` and collection options, including `--batch-size 32 --cuda-graphs` (both are recorded in `collection.json`; `--kv-pool-gb` may differ, use 20 or slightly less if the vGPU reports less free memory).
- Split the workers, e.g. `--shard 0/2` on one machine and `--shard 1/2` on the other (`collect.sh RUN 2 "0"` and `collect.sh RUN 2 "1"`); the second machine needs the first one's `collection.json`.
- Pack and copy one machine's shards to the other (`vm2/pack.sh`), each machine runs `engine_run verify --run-dir <run> --references <run>/references.jsonl --shard k/2` on its own problems (replay is bit-exact only on the GPU type that collected them), then `engine_run merge` and step 4 above with `--skip-verify` added (it is not recorded in `experiment.json`).
- The L40S rate with batching is not measured yet (`vm2/speedtest_batch.sh`). With a similar rate, two machines halve the ~9 h of collection; the copy and the extra coordination cost part of that.

## Open decisions

1. References: prepare on VM2 over the slow connection, or prepare on KAIST and copy (recommended if KAIST is reachable for a copy).
2. KAIST as a second collector: only worth it if setting it up and copying shards takes less than the ~4–5 h it saves.
3. Shards after `cache.pt` is verified: keep (~22 GB, can rebuild the cache) or delete.
4. Training on the CPU (~2–3 h, estimated) is enough for 3.5M rows; disk-reading GPU training is only needed for more rows (every token, or 1 in 4 at cap 4096).
5. Benchmark (phase 6): needs a few hours of code to use the bandit router in the evaluation harness; can be written during collection.
6. KAIST cleanup: keep or delete `Standard-0.6B` (benchmark baseline only); copy `math200/` to local storage or delete it.
