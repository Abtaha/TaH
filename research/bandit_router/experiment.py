"""Run the larger experiment unattended; resume saved collection shards."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("research/bandit_router/math200"))
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--max-reference-tokens", type=int, default=1024)
    p.add_argument("--backend", choices=["reference", "engine"], default="reference")
    p.add_argument("--model", default="models/TaH-plus-0.6B")
    p.add_argument("--seed", type=int, default=42)
    # Scale-out options (engine backend). Defaults reproduce earlier runs.
    p.add_argument("--keep-mode", choices=["all", "uniform", "smart"], default="all")
    p.add_argument("--keep-rate", type=float, default=1.0)
    p.add_argument("--smart-gap-cutoff", type=float, default=None)
    p.add_argument("--validation-keep-rate", type=float, default=1.0)
    p.add_argument("--low-memory-training", action="store_true")
    p.add_argument("--feature-storage", choices=["float16", "int8"], default="float16",
                   help="int8 training rows (validation stays float16); implies --low-memory-training")
    p.add_argument("--prepare-only", action="store_true",
                   help="stop after references.jsonl; then run sharded engine_run collect workers and merge")
    p.add_argument("--skip-verify", action="store_true",
                   help="history replay already ran per machine with engine_run verify --shard")
    # Batched collection (engine backend) and run-time options; defaults reproduce earlier runs.
    p.add_argument("--batch-size", type=int, default=1, help="engine_run collect --batch-size")
    p.add_argument("--cuda-graphs", action="store_true", help="engine_run collect --cuda-graphs")
    p.add_argument("--kv-pool-gb", type=float, default=None, help="engine_run collect --kv-pool-gb")
    p.add_argument("--train-threads", type=int, default=4, help="train_sweep --threads")
    p.add_argument("--generation-max-tokens", type=int, default=512, help="tokens per final generation check")
    args = p.parse_args()
    new_defaults = dict(keep_mode="all", keep_rate=1.0, smart_gap_cutoff=None, validation_keep_rate=1.0,
                        low_memory_training=False, prepare_only=False, skip_verify=False, feature_storage="float16",
                        batch_size=1, cuda_graphs=False, kv_pool_gb=None, train_threads=4,
                        generation_max_tokens=512)
    batching = [*(["--batch-size", args.batch_size] if args.batch_size != 1 else []),
                *(["--cuda-graphs"] if args.cuda_graphs else []),
                *(["--kv-pool-gb", args.kv_pool_gb] if args.kv_pool_gb is not None else [])]
    if batching and args.backend != "engine":
        raise ValueError("--batch-size, --cuda-graphs and --kv-pool-gb require --backend engine")
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "experiment.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("prepare_only", "skip_verify") and not (k in new_defaults and v == new_defaults[k])}
    config_path = root / "experiment.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Experiment settings changed; use a new output directory")
    config_path.write_text(json.dumps(config, indent=2))
    start = time.time()

    def status(stage, **extra):
        report = {"stage": stage, "elapsed_seconds": time.time() - start, **extra}
        temporary = root / "status.json.tmp"
        temporary.write_text(json.dumps(report, indent=2))
        temporary.replace(root / "status.json")
        print(json.dumps(report), flush=True)

    def run(stage, module, *arguments):
        status(stage)
        subprocess.run([sys.executable, "-u", "-m", f"research.bandit_router.{module}", *map(str, arguments)], check=True)

    try:
        references = root / "references.jsonl"
        if not references.exists():
            run("preparing_references", "prepare_math", "--output", references,
                "--count", args.count, "--max-reference-tokens", args.max_reference_tokens,
                "--model", args.model, "--seed", args.seed)
        manifest = json.loads(references.with_suffix(".manifest.json").read_text())
        if manifest["problems"] != args.count or manifest["max_reference_tokens"] != args.max_reference_tokens:
            raise ValueError("Prepared reference settings differ from this run")
        if args.prepare_only:
            status("references_prepared", references=str(references))
            return
        sampling = []
        if args.keep_mode != "all":
            if args.backend != "engine":
                raise ValueError("Token sampling requires --backend engine")
            sampling = ["--keep-mode", args.keep_mode, "--keep-rate", args.keep_rate,
                        "--validation-keep-rate", args.validation_keep_rate]
            if args.smart_gap_cutoff is not None:
                sampling += ["--smart-gap-cutoff", args.smart_gap_cutoff]
        if not (root / "cache.pt").exists():
            run("collecting", "engine_run" if args.backend == "engine" else "collect_large",
                *(["collect"] if args.backend == "engine" else []), "--references", references,
                "--output-dir", root, "--max-reference-tokens", args.max_reference_tokens,
                "--model", args.model, "--seed", args.seed, *sampling,
                *(["--feature-storage", args.feature_storage] if args.feature_storage != "float16" else []),
                *batching)
        if args.skip_verify:
            status("verifying_history_skipped", note="replayed per machine with engine_run verify --shard")
        else:
            run("verifying_history", "engine_run" if args.backend == "engine" else "verify_cache",
                *(["verify"] if args.backend == "engine" else []),
                "--cache", root / "cache.pt", "--max-problems", 3,
                *(["--model", args.model] if args.backend == "engine" else []))
        run("training_sweep", "train_sweep", "--cache", root / "cache.pt", "--output-dir", root / "training",
            "--seed", args.seed,
            *(["--low-memory"] if args.low_memory_training or args.feature_storage == "int8" else []),
            *(["--threads", args.train_threads] if args.train_threads != 4 else []))
        run("auditing_selected_router", "audit_results", "--run-dir", root)
        for policy in ("imitation", "bandit"):
            run(f"generation_{policy}", "engine_run" if args.backend == "engine" else "run", "generate",
                "--router", root / "training/selected_router.pt", "--model", args.model, "--seed", args.seed,
                "--policy", policy, "--max-tokens", args.generation_max_tokens, "--output", root / f"generation_{policy}.json")
        status("complete", summary=str(root / "training/summary.json"))
    except Exception as error:
        status("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
