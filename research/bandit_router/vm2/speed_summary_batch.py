"""Summarize one batched speed-test setting: steady-state tokens/s, GPU use.

The rate is taken from each worker's log at the last finished problem while its queue
still had problems for every lane (completed <= total - B): after that, lanes go idle
and the rate falls. tokens_computed counts every lane-step, including problems in flight.
"""
import json
import statistics
import sys
from pathlib import Path

directory, batch, processes, graphs, cap = Path(sys.argv[1]), *map(int, sys.argv[2:6])
references = Path(sys.argv[6]).name if len(sys.argv) > 6 else None
pool_gb = float(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] else None
rates, problems, paths, device, steady, errors, occupancy = [], 0, set(), None, True, [], []
for log in sorted(directory.glob('worker*.log')):
    text = log.read_text(errors='replace')
    lines = [json.loads(line) for line in text.splitlines()
             if line.startswith('{') and '"collecting_engine"' in line]
    if 'Traceback' in text or 'OutOfMemoryError' in text:
        errors.append(f'{log.name}: ' + text.strip().splitlines()[-1][:200])
    if not lines:
        continue
    full = [p for p in lines if p['completed_problems'] <= p['total_problems'] - batch]
    steady &= bool(full)
    p = (full or lines)[-1]
    rates.append(p['tokens_computed'] / p['seconds_this_run'])
    if 'lane_occupancy' in p:
        occupancy.append(p['lane_occupancy'])
    problems += lines[-1]['completed_problems']
    paths.add(p['step_path'])
    device = p.get('device')
# gpu.csv rows: utilization %, memory MiB[, power W]
gpu = [tuple(map(float, line.split(','))) for line in open(directory / 'gpu.csv') if line.strip()] \
    if (directory / 'gpu.csv').exists() else []
power = [row[2] for row in gpu if len(row) > 2]
print(json.dumps({'device': device, 'batch_size': batch, 'processes': processes, 'cuda_graphs': bool(graphs),
                  'max_reference_tokens': cap, 'references': references, 'kv_pool_gb': pool_gb, 'step_paths': sorted(paths),
                  'processes_reporting': len(rates), 'problems_finished': problems,
                  'tokens_per_second_total': round(sum(rates), 1), 'all_lanes_busy': steady and bool(rates),
                  'lane_occupancy': round(min(occupancy), 3) if occupancy else None,
                  'gpu_util_mean': round(statistics.mean(row[0] for row in gpu), 1) if gpu else None,
                  'gpu_mem_max_mib': max(row[1] for row in gpu) if gpu else None,
                  'gpu_power_mean_w': round(statistics.mean(power), 1) if power else None,
                  'gpu_power_max_w': max(power) if power else None, 'errors': errors}))
