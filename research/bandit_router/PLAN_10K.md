# Plan: bandit router on 10K MoT math problems

Working plan for scaling the engine-backed bandit router from 500 to 10,000 MoT math problems, as of December 2, 2026. Times marked *estimated* are not yet measured; the Phase 3 speed test replaces them.

Branch: `bandit-10k` (based on `bandit-500`). Previous result: [math500_engine_20261201/RESULTS.md](math500_engine_20261201/RESULTS.md).

## Status

| Phase | Status |
| --- | --- |
| 0. Rerun the 500-problem engine experiment | Done: [RESULTS.md](math500_engine_20261201/RESULTS.md). Bandit 0.6600 vs imitation 0.6620 validation NLL (−0.30%), not separated from zero. |
| 1. Measure MoT math solution lengths | Done: `/root/phase1_lengths/` on the KAIST server. |
| 2a. Token-sampling study | Done: [sampling_study_20261201/](sampling_study_20261201/) (summary below). |
| 2b. Code for sharding, sampling, merge and low-memory training | Done on this branch, tested (below). Not yet committed. |
| 2c. KAIST cleanup | Command list prepared; waiting for approval. |
| 2d. VM2 kit (no shared access needed) | Done: [vm2/](vm2/), rehearsed on KAIST. Waiting for the VM2 operator to run `setup.sh`. |
| 3. Speed test | KAIST done: 6 workers, 54.9 tokens/s. VM2: `vm2/speedtest.sh`. |
| 3b. Batched collection | Done: [PLAN_BATCHING.md](PLAN_BATCHING.md). RTX 3090, cap 4096: one process, `--batch-size 32 --cuda-graphs --kv-pool-gb 20`, 857 tokens/s (13.6x the best batch-1 setting). L40S not yet measured. |
| 4. Collection on two VMs | – |
| 5. Merge and training on VM2 | – |
| 6. Benchmark on VM2 | – |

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

One worker processes one problem and one token at a time, eagerly. It is limited by Python kernel-launch overhead: about **10.5 tokens/s** on the L40S, with the GPU about 17% busy. Removing per-token GPU waits did not speed up a single worker (measured), so the speedup has to come from running several workers per GPU.

## Two-VM collection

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

## Storage and memory (cap 2048)

| Option | Rows saved | Shards | + `cache.pt` (peak on VM2) | RAM for training |
| --- | ---: | ---: | ---: | --- |
| Every token | ~15.3M | ~94 GB | ~188 GB | does not fit in 32 GB: needs disk-reading training |
| Uniform 1 in 4 (validation also 1 in 4) | ~3.8M | ~24 GB | ~48 GB | ~24 GB, fits with `--low-memory` |
| Uniform 1 in 8 | ~1.9M | ~12 GB | ~24 GB | ~12 GB |

Cap 4096 multiplies these by about 1.7; 1 in 4 at cap 4096 (~39 GB) does not fit in RAM either. Shards are the per-problem files written during collection; `cache.pt` is the merged copy training loads. The shards can be deleted once `cache.pt` is checked, or kept to rebuild it. For comparison, the whole 0.6B checkpoint is 1.3 GB.

## Time estimates (cap 2048)

Collection assumes 3–5x per VM from several workers (*estimated*), about 84 tokens/s total in the middle case.

| Stage | Every token | Uniform 1 in 4 | Uniform 1 in 8 |
| --- | ---: | ---: | ---: |
| Setup, VM2 install, speed test | ~1 day | ~1 day | ~1 day |
| **Collection, 2 VMs** | **~2.1 days (1.7–2.8)** | **same** | **same** |
| Final copy + merge | ~1–1.5 h | ~20–30 min | ~10–15 min |
| Training sweep (5 penalties) | ~3–6 h on GPU, new code | ~2–3 h CPU | ~1–1.5 h CPU |
| Benchmark, 1 VM | ~3–8 h | ~3–8 h | ~3–8 h |
| **Total** | **~3.5–4.5 days** | **~3.5–4 days** | **~3.5–4 days** |

- Collection time is the same for all options, because every token is computed.
- Training is scaled from Phase 0 (361K rows: 11 minutes for the sweep on CPU).
- Every token needs about 0.5–1 day of new training code (disk-reading data loader, GPU training). It can be written during collection. If it is not ready, train on a random subset of the saved rows: full data can be subsampled later, but 1 in 4 data cannot be expanded later.
- Benchmark: GSM8K test (1,319) + MATH500 (500) × bandit, imitation and entropy, about 13–14M generated tokens at an estimated 1,000–2,000 tokens/s. It needs a few hours of code first to use the bandit router in the evaluation harness; that can also be written during collection.
- Cap 4096: collection ~3.5 days (2.8–4.7), training ~1.7x longer, total ~5–6.5 days.

## Code on this branch

- `engine_run.py collect --shard k/n`: split the problem list across workers and machines; per-shard progress files.
- `engine_run.py collect --keep-mode uniform --keep-rate r --validation-keep-rate r`: token sampling; all tokens' losses are always saved. (`smart` exists but is not recommended.)
- `engine_run.py merge`: combine shards from any number of workers with a preallocated matrix; refuses missing or mismatched shards.
- `engine_run.py verify --shard k/n [--run-dir … --references …]`: replay check per machine, directly from shards.
- `engine.py`: `EnginePairs.step_device`, one host synchronization per token; features copied once per problem.
- `train_sweep.py --low-memory`: float16 features gathered by index, no copies; supports row weights.
- `audit_results.py`: no float32 copy of the features.
- `experiment.py`: passes the options through; `--prepare-only`, `--skip-verify`, `--low-memory-training`.
- `sampling_study.py`, `test_scaleout.py`: the study above and tests for all of this.

Checks:

- CPU tests: `test_scaleout.py`, `test_engine.py`, `test_core.py`, `tah/engine/tests/test_engine.py`: 51 passed, 1 skipped (pre-existing skip).
- Real GPU: the new collector reproduced Phase 0's first 3 problems bit for bit (2,707 rows: features, losses, rows, histories).

## Example commands (cap 2048)

For **int8 training rows with 1 in 2 tokens** (validation float16, 1 in 4), replace the sampling options in the worker and training commands below with:

```bash
--keep-mode uniform --keep-rate 0.5 --validation-keep-rate 0.25 --feature-storage int8
```

The commands below show float16 with 1 in 4.

Prepare once on KAIST:

```bash
.venv-tah/bin/python -u -m research.bandit_router.experiment --backend engine \
  --model /root/TaH-new-inference/models/TaH-plus-0.6B --seed 42 --count 10000 \
  --max-reference-tokens 2048 --output-dir research/bandit_router/math10k_engine_<date> --prepare-only
```

Worker *k* of *W* (on whichever VM owns it):

```bash
.venv-tah/bin/python -u -m research.bandit_router.engine_run collect \
  --references research/bandit_router/math10k_engine_<date>/references.jsonl \
  --output-dir research/bandit_router/math10k_engine_<date> \
  --model /root/TaH-new-inference/models/TaH-plus-0.6B --seed 42 --max-reference-tokens 2048 \
  --keep-mode uniform --keep-rate 0.25 --validation-keep-rate 0.25 --shard k/W
```

On VM2, after all shards are present:

```bash
.venv-tah/bin/python -m research.bandit_router.engine_run merge \
  --references research/bandit_router/math10k_engine_<date>/references.jsonl \
  --output-dir research/bandit_router/math10k_engine_<date>
.venv-tah/bin/python -u -m research.bandit_router.experiment --backend engine \
  --model /root/TaH-new-inference/models/TaH-plus-0.6B --seed 42 --count 10000 \
  --max-reference-tokens 2048 --output-dir research/bandit_router/math10k_engine_<date> \
  --keep-mode uniform --keep-rate 0.25 --validation-keep-rate 0.25 --low-memory-training --skip-verify
```

Before the `--skip-verify` run, each VM runs `engine_run verify --run-dir … --references … --shard k/W` for one of its workers.

## Open decisions

1. Storage: every token (needs the new training code and ~190 GB on VM2), **int8 with uniform 1 in 2** (~24 GB, needs the 1–2 hour 8-bit storage change), uniform 1 in 4 in float16 (no new code), or 1 in 8.
2. Cap: 2048, or 4096 if the speed test shows enough throughput (with 1 in 8, or every token with the new code).
3. KAIST cleanup: keep or delete `Standard-0.6B` (benchmark baseline only); copy `math200/` to local storage or delete it.
4. VM2 access: SSH alias, and whether KAIST and VM2 can reach each other directly (otherwise the shard sync goes through a local PC that must stay connected).
