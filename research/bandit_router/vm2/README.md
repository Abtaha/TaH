# VM2 runbook: collecting bandit-router data on a second machine

This folder lets a second GPU machine (VM2) collect part of the 10K-problem bandit-router dataset without any connection to the KAIST server. The two machines share nothing live: each collects its own problems, and the finished files are copied once at the end.

What VM2 needs: Linux, an NVIDIA GPU (compute capability ≥ 8.0, e.g. RTX 3090), CUDA Toolkit 12.x with `nvcc`, Python 3.10 with development headers (`python3.10-dev`), git, about 40 GB free disk for setup plus the collected data, and internet access for the install and the model download.

Everything runs from the repository root. Each step prints what it does; send back the files named under **Send back**.

## 1. Get the code

```bash
git clone https://github.com/Abtaha/TaH.git
cd TaH
git checkout bandit-10k
git log -1 --format=%H        # send this commit hash back
```

## 2. Set up and self-check (about 30–60 minutes, mostly installing)

```bash
bash research/bandit_router/vm2/setup.sh
```

It:

1. checks the GPU, `nvcc`, Python headers, disk and RAM;
2. creates `.venv-tah` with the exact package versions of the KAIST environment (`requirements-lock.txt`);
3. downloads the checkpoint `nics-efc/TaH-plus-0.6B` at the pinned revision into `models/TaH-plus-0.6B` (skipped if it is already there) and checks its file hashes;
4. runs the CPU test suite and the GPU prefill tests;
5. runs a small cross-machine check: collects 3 known problems so the KAIST side can compare the numbers with its own;
6. packs the results into `research/bandit_router/vm2/out/setup_report.tgz`.

It stops at the first failed check and says which one.

**Send back:** `research/bandit_router/vm2/out/setup_report.tgz` (about 20 MB) and the commit hash.

## 3. Speed test (about 50 minutes)

```bash
bash research/bandit_router/vm2/speedtest.sh
```

Runs 1, 2, 4, 6 and 8 collector workers for 10 minutes each and measures tokens per second.

**Send back:** `research/bandit_router/vm2/out/speedtest.jsonl`.

### Batched speed test (optional, minutes per setting)

Collection can run many problems at once in one process (`--batch-size`, `--cuda-graphs`, `--kv-pool-gb`; see below). To measure it:

```bash
MAX_REF=4096 KV_POOL_GB=20 CONFIGS="32:1" DURATION=300 REFS=<references with solutions near the cap> \
  bash research/bandit_router/vm2/speedtest_batch.sh
```

`CONFIGS` lists `batch:processes` pairs; the defaults and all options are in the script header. Each setting appends one line to `research/bandit_router/vm2/out/speedtest_batch.jsonl` (tokens/s while every lane is busy, lane occupancy, GPU memory, utilization and power). Measured on an RTX 3090 at cap 4,096: B=32 with a 20 GiB pool, 857 tokens/s, against about 63 tokens/s for the best one-problem-per-worker setting.

**Send back:** `research/bandit_router/vm2/out/speedtest_batch.jsonl`.

## 4. Collection (runs in the background)

**Single machine (main path):** VM2 collects all 10K problems alone in one batched process (about 9 hours at cap 4,096), then trains. One script runs everything in order, in the background (full guide: [PIPELINE.md](PIPELINE.md)):

```bash
bash research/bandit_router/vm2/run_10k.sh start research/bandit_router/math10k_engine_20261202
bash research/bandit_router/vm2/run_10k.sh status research/bandit_router/math10k_engine_20261202
```

1. **Problem list** (`experiment.py --prepare-only`; reused if `references.jsonl` is already in the run folder, e.g. copied from KAIST).
2. **Collection**: one batched process (`--batch-size 32 --cuda-graphs --kv-pool-gb 20`), merged into `cache.pt` at the end.
3. **History replay check, training sweep, audit, generation checks** (`experiment.py`).

Before collecting it checks free disk (shards and `cache.pt`, ~22 GB each with the defaults), RAM, and that no other job uses the GPU. If it stops, run the same `start` command again: nothing finished is redone. Settings are environment variables at the top of `run_10k.sh` (defaults: cap 4,096, 10,000 problems, float16, 1 in 8 training tokens, 1 in 4 validation tokens); keep them the same for every restart of one run. `STAGES=collect` stops after `cache.pt`; `STAGES=train` runs only step 3.

**Not enough space on this disk?** Keep the shards on another disk: `start RUN_DIR --shards-dir /other/disk/shards`. The run folder then links `shards` to that folder; `cache.pt`, training and logs stay in the run folder. The run folder itself may also be on another disk (give its full path). `run_10k.sh check RUN_DIR [--shards-dir DIR]` runs only the checks.

Step by step, the same commands are in [PLAN_10K.md, Example commands](../PLAN_10K.md#example-commands-single-machine-cap-4096). The rest of this section covers the optional two-machine split.


You will receive a run folder name, two files and a worker range, for example:

- `references.jsonl` (the 10K problems) and `collection.json` (the exact settings),
- workers `4 5 6 7` of `8` total, and the collection options line.

Put both files into `research/bandit_router/<RUN>/`, then start:

```bash
bash research/bandit_router/vm2/collect.sh research/bandit_router/<RUN> 8 "4 5 6 7" <options line you received>
```

With batched collection the options line contains, for example, `--batch-size 32 --cuda-graphs --kv-pool-gb 20` and you run **one worker per GPU**:

- `--batch-size B`: problems computed together in one process.
- `--cuda-graphs`: replays each step as one CUDA graph (several times faster).
- `--kv-pool-gb G`: one shared KV cache of G GiB for all B problems. A problem starts only when its full length fits, so it never runs out mid-way. Use about 20 on a 24 GB card with nothing else on the GPU. If a single problem does not fit, the worker stops with an error saying `--kv-pool-gb is too small`.

`--batch-size` and `--cuda-graphs` are part of `collection.json`, so they must match KAIST's. `--kv-pool-gb` only affects speed and memory and may differ between machines.

Workers run in the background (closing the terminal or SSH session is fine). If the machine restarts or a worker stops, run **the same command again**: finished problems are skipped. `collect.sh` refuses to start if the settings or code differ from KAIST's (`collection.json` must match exactly).

Check progress at any time:

```bash
bash research/bandit_router/vm2/status.sh research/bandit_router/<RUN> 8 "4 5 6 7"
```

**Send back:** the status output now and then (it is a few lines of text).

## 5. Package the results

When `status.sh` shows every worker finished:

```bash
bash research/bandit_router/vm2/pack.sh research/bandit_router/<RUN> 8 "4 5 6 7"
```

It writes `research/bandit_router/<RUN>/vm2_shards.tar` and `vm2_shards.sha256`. Upload both to the agreed shared storage. Do not delete anything on VM2 until the KAIST side confirms the files arrived intact.

## Notes

- Nothing here sends data anywhere by itself; all transfers are the files you choose to send.
- The GPU is used fully during collection; avoid running other GPU jobs at the same time.
- If something fails, send the last 50 lines of the relevant log in `research/bandit_router/<RUN>/logs/` or of the setup output.
