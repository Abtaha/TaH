"""experiment.py command lines and experiment.json (no subprocesses run)."""
import json
import sys
from pathlib import Path

import pytest

from . import experiment

HERE = Path(__file__).parent


def run_experiment(monkeypatch, root, *options, count=10, cap=4096):
    """Run experiment.main with the stages recorded instead of executed; return the commands."""
    root.mkdir(parents=True, exist_ok=True)
    (root / 'references.jsonl').write_text('')
    (root / 'references.manifest.json').write_text(json.dumps(dict(problems=count, max_reference_tokens=cap)))
    commands = []
    monkeypatch.setattr(experiment.subprocess, 'run', lambda command, check: commands.append(command[3:]))
    monkeypatch.setattr(sys, 'argv', ['experiment', '--output-dir', str(root), '--count', str(count),
                                      '--max-reference-tokens', str(cap), *options])
    experiment.main()
    return {command[0].rsplit('.', 1)[-1] + ('_' + command[1] if command[1] in ('collect', 'verify', 'generate')
                                             else ''): command[1:] for command in commands}


def option(command, flag):
    return command[command.index(flag) + 1]


def test_single_machine_options_reach_collect_train_and_generation(monkeypatch, tmp_path):
    commands = run_experiment(
        monkeypatch, tmp_path / 'run', '--backend', 'engine', '--seed', '42', '--keep-mode', 'uniform',
        '--keep-rate', '0.125', '--validation-keep-rate', '0.25', '--low-memory-training',
        '--batch-size', '32', '--cuda-graphs', '--kv-pool-gb', '20', '--train-threads', '8',
        '--generation-max-tokens', '4096')
    collect = commands['engine_run_collect']
    assert option(collect, '--batch-size') == '32' and '--cuda-graphs' in collect
    assert float(option(collect, '--kv-pool-gb')) == 20 and option(collect, '--max-reference-tokens') == '4096'
    assert option(collect, '--keep-rate') == '0.125' and '--feature-storage' not in collect
    train = commands['train_sweep']
    assert option(train, '--threads') == '8' and '--low-memory' in train
    assert option(commands['engine_run_verify'], '--cache').endswith('cache.pt')
    assert option(commands['engine_run_generate'], '--max-tokens') == '4096'
    config = json.loads((tmp_path / 'run' / 'experiment.json').read_text())
    assert {k: config[k] for k in ('batch_size', 'cuda_graphs', 'kv_pool_gb', 'train_threads',
                                   'generation_max_tokens')} == dict(
        batch_size=32, cuda_graphs=True, kv_pool_gb=20.0, train_threads=8, generation_max_tokens=4096)


def test_default_options_keep_earlier_command_lines(monkeypatch, tmp_path):
    commands = run_experiment(monkeypatch, tmp_path / 'run', '--backend', 'engine', count=500, cap=1024)
    collect, train = commands['engine_run_collect'], commands['train_sweep']
    assert not {'--batch-size', '--cuda-graphs', '--kv-pool-gb'} & set(collect)
    assert '--threads' not in train and '--low-memory' not in train
    assert option(commands['engine_run_generate'], '--max-tokens') == '512'


@pytest.mark.parametrize('run', ['math500_engine_20261110', 'math500_engine_20261201'])
def test_default_arguments_reproduce_saved_experiment_json(monkeypatch, tmp_path, run):
    saved = (HERE / run / 'experiment.json').read_text()
    config = json.loads(saved)
    root = tmp_path / 'run'
    run_experiment(monkeypatch, root, '--backend', config['backend'], '--model', config['model'],
                   '--seed', str(config['seed']), '--prepare-only',
                   count=config['count'], cap=config['max_reference_tokens'])
    written = (root / 'experiment.json').read_text()
    assert written == saved.replace(json.dumps(config['output_dir']), json.dumps(str(root)))
    # Resuming the saved run with default arguments is accepted (same settings).
    run_experiment(monkeypatch, root, '--backend', config['backend'], '--model', config['model'],
                   '--seed', str(config['seed']), count=config['count'], cap=config['max_reference_tokens'])


def test_batched_options_need_engine_backend(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='require --backend engine'):
        run_experiment(monkeypatch, tmp_path / 'run', '--batch-size', '32')
