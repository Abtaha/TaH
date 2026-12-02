# Running the 10K pipeline on VM2

How to run the whole 10K bandit-router job on VM2 with one script: the batched collection of all 10,000 problems, then training. Only VM2 is used; no other machine runs anything at the same time.

Script: [`run_10k.sh`](run_10k.sh). Background: [PLAN_10K.md](../PLAN_10K.md) (why these settings) and [PLAN_BATCHING.md](../PLAN_BATCHING.md) (how batched collection works and how it was checked).

## What it does

| Step | What happens | Time (RTX 3090, estimated) |
| --- | --- | ---: |
| 1. Problem list | Uses `references.jsonl` if it is already in the run folder; otherwise selects the 10K problems from MoT (slow over a slow connection) | none (provided) |
| 2. Collection | One process computes 32 problems at a time (`--batch-size 32 --cuda-graphs --kv-pool-gb 20`), writes one shard file per problem, and merges them into `cache.pt` at the end | ~9 h |
| 3. Training and checks | Replays 3 problems bit for bit, trains the router (5 penalties, CPU, 8 threads), audits the selected router, runs two generation checks | ~3 h |

Settings (defaults; see [Settings](#settings)): cap 4,096 tokens, 10,000 problems, seed 42, float16 features, 1 in 8 training tokens and 1 in 4 validation tokens saved (~3.5M rows, ~22 GB).

## Before the first run

1. **Code:** the repository on branch `bandit-10k`, at the commit you were given (`git log -1`).
2. **Setup:** `bash research/bandit_router/vm2/setup.sh` has finished with `SETUP OK` (environment, checkpoint in `models/TaH-plus-0.6B`, tests). See [README.md](README.md), steps 1–2.
3. **Problem list:** you received `references.jsonl.gz` and `references.manifest.json`. Put them into the run folder:

   ```bash
   RUN=research/bandit_router/math10k_engine_20261202
   mkdir -p $RUN
   gunzip -c references.jsonl.gz > $RUN/references.jsonl
   cp references.manifest.json $RUN/
   sha256sum $RUN/references.jsonl     # must equal the value you were given
   ```

   For the list prepared on 2026-12-02 (10,000 problems, 25,610,978 reference tokens, cap 4,096, seed 42), the SHA-256 of `references.jsonl` is `d5d2b3b9c07c1d2c3b271fcd4509af3667561272e99345dffa6c5f4359d4571f`.

   Do not copy any other file from another machine into the run folder.

4. **Space:** about 22 GB for the shards and 22 GB for `cache.pt` (~45 GB in one place, or split with `--shards-dir`, below), and 32 GB of RAM with nothing else large running. The script checks this before starting.

## Run

From the repository root:

```bash
bash research/bandit_router/vm2/run_10k.sh start research/bandit_router/math10k_engine_20261202
```

It starts in the background and prints where the log is. Closing the terminal or SSH session is fine.

**Shards on another disk:** if the disk with the repository is too small, keep the shards elsewhere:

```bash
bash research/bandit_router/vm2/run_10k.sh start research/bandit_router/math10k_engine_20261202 \
  --shards-dir /path/on/other/disk/math10k_shards
```

The run folder then contains a link `shards -> /path/on/other/disk/math10k_shards`; `cache.pt`, training results and logs stay in the run folder. The run folder itself may also be on another disk: give its full path instead of `research/bandit_router/...`. Use the same `--shards-dir` on every restart.

**Only check space, RAM and GPU:** `run_10k.sh check RUN [--shards-dir DIR]`.

## Watch progress

```bash
bash research/bandit_router/vm2/run_10k.sh status research/bandit_router/math10k_engine_20261202
```

Example during collection:

```
pipeline: running (pid 12345)
collection: 4120/10000 problems, 820 tok/s finished-problem rate, 850 tok/s computed, lanes busy 98%, ~5.2 h left
```

During training it shows `experiment.py stage: training_sweep`; at the end `experiment.py stage: complete` and the selected λ. The full log is `RUN/logs/pipeline.log`.

## If it stops

Run **the same `start` command again** (same settings, same `--shards-dir`). Nothing finished is redone:

- the problem list is reused;
- finished problems are skipped (each has its own shard file);
- if `cache.pt` exists, collection is skipped;
- finished training penalties are reused.

`status` shows `pipeline: not running` and the last log lines, including any error. Common causes:

| Message | Meaning | What to do |
| --- | --- | --- |
| `not enough disk space` | estimated shards + `cache.pt` do not fit | free space, use `--shards-dir`, or another run folder |
| `another process uses the GPU` | something else is on the GPU (`nvidia-smi`) | stop it; `FORCE=1` to start anyway |
| `--kv-pool-gb is too small` | the GPU has less free memory than expected | `KV_POOL_GB=18 bash ... start ...` (does not change results) |
| `Collection settings changed` / `Experiment settings changed` | settings differ from the first start | use the original settings |
| process killed during merge or training (out of memory) | RAM peak ~23–27 GB | close other programs, then restart |

## Settings

Environment variables in front of the command, for example `KV_POOL_GB=18 bash research/bandit_router/vm2/run_10k.sh start RUN`. **Keep them the same for every start of one run** (except `KV_POOL_GB`, `TRAIN_THREADS`, `STAGES`, `FORCE`, which do not change results).

| Variable | Default | Meaning |
| --- | --- | --- |
| `COUNT` | 10000 | problems |
| `CAP` | 4096 | longest reference solution (tokens) |
| `SEED` | 42 | problem selection and train/validation split |
| `KEEP_MODE` | uniform | `all` saves every token (~160 GB; does not fit in RAM for training) |
| `KEEP_RATE` | 0.125 | share of training tokens saved |
| `VAL_KEEP_RATE` | 0.25 | share of validation tokens saved |
| `FEATURE_STORAGE` | float16 | `int8` halves training rows' size (tested: no loss in quality) |
| `BATCH` | 32 | problems per step |
| `KV_POOL_GB` | 20 | shared KV cache on the GPU; lower it if the GPU has less free memory |
| `TRAIN_THREADS` | 8 | CPU threads for training |
| `GEN_TOKENS` | 4096 | tokens per final generation check |
| `STAGES` | all | `collect`: stop after `cache.pt`; `train`: only step 3 |
| `MODEL` | models/TaH-plus-0.6B | checkpoint folder |
| `FORCE` | 0 | 1: start despite failed space/GPU checks |

## Results

In the run folder:

- `training/summary.json`: selected penalty and epoch, validation numbers;
- `training/selected_router.pt`: the trained router;
- `training/audit.json`: audit of the selected router;
- `cache.verification.json`: the replay check;
- `generation_imitation.json`, `generation_bandit.json`: generation checks;
- `references.manifest.json`, `collection.json`, `experiment.json`: provenance.

**Send back:** the `training/` folder (a few MB), `cache.verification.json`, both `generation_*.json`, `collection.json`, `experiment.json` and `logs/pipeline.log`. Keep `cache.pt` and the shards on VM2 until the results have been checked (the shards can rebuild `cache.pt`).

## Tested

End to end on the KAIST L40S (December 2, 2026) with a small configuration: 24 problems, cap 1,024, batch 8, shards on a linked folder. Problem list, batched collection (336 tokens/s), merge, bit-exact replay of 3 problems, training, audit and generation checks all completed. The full-size run has not been done yet.
