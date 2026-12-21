"""Run a bounded RepairPrint stage."""
import argparse
import json
import os
from pathlib import Path

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/experiments/full.yaml"))
    cli.add_argument("--stage", choices=("inventory", "pilot", "extract", "experiments", "retrieval", "report"), default="experiments")
    cli.add_argument("--cohort", choices=("public", "codenet"), default="public")
    cli.add_argument("--gpus", choices=("auto", "0", "1", "2"), default="auto")
    cli.add_argument("--cpu-workers", default="auto")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    config = json.loads(args.config.read_text())
    limit = min(len(os.sched_getaffinity(0)), int(os.getenv("NCPUS", "1")), 16)
    workers = limit if args.cpu_workers == "auto" else min(limit, max(1, int(args.cpu_workers)))
    from . import cohort
    if args.stage == "inventory":
        cohort.inventory()
    elif args.stage in ("pilot", "extract"):
        target = args.cohort if args.stage == "extract" else "public"
        output = Path("data/processed") / target
        if not args.resume or not all((output / f).stat().st_size if (output / f).exists() else False
                                      for f in ("records.parquet", "features.parquet", "receipt.json")):
            cohort.run(target, workers, config["codenet_target_cap"])
    elif args.stage in ("experiments", "retrieval"):
        from . import experiments
        getattr(experiments, args.stage)(args.cohort, config)
    else:
        from .report import run
        run()

if __name__ == "__main__":
    main()
