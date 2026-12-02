"""Summarize one speed-test configuration: total and per-worker tokens/s, GPU use."""
import glob
import json
import statistics
import sys
from pathlib import Path

directory, workers = Path(sys.argv[1]), int(sys.argv[2])
files = glob.glob(str(directory / "run" / f"progress.shard*of{workers}.json")) if workers > 1 else \
    glob.glob(str(directory / "run" / "progress.json"))
rates, problems, device = [], 0, None
for f in files:
    p = json.load(open(f))
    rates.append(p["tokens_this_run"] / p["seconds_this_run"])
    problems += p["completed_problems"]
    device = p.get("device")
gpu = []
if (directory / "gpu.csv").exists():
    gpu = [tuple(map(float, line.split(","))) for line in open(directory / "gpu.csv") if line.strip()]
print(json.dumps({"device": device, "workers": workers, "workers_reporting": len(rates),
                  "problems_finished": problems, "tokens_per_second_total": round(sum(rates), 2),
                  "tokens_per_second_per_worker": round(sum(rates) / max(1, len(rates)), 2),
                  "gpu_util_mean": round(statistics.mean(u for u, _ in gpu), 1) if gpu else None,
                  "gpu_mem_max_mib": max(m for _, m in gpu) if gpu else None}))
