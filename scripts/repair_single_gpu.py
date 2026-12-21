"""Run both resumable repair shards on one locked GPU."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess

from repair_gpu_session import assigned_device


def main():
    with ExitStack() as locks:
        device = assigned_device(locks)
        print(f"Selected GPU {device}", flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        python = "/home/swaminathanj/research_artifacts/NameSem/env/bin/python"
        for shard in (0, 1):
            log_path = Path(f"logs/generate.{shard}.{os.environ['PBS_JOBID']}.log")
            with log_path.open("w") as log:
                result = subprocess.run(
                    [python, "content/files/generate_repairs.py", str(shard), "--device-index", "0"],
                    env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            if result.returncode:
                raise RuntimeError(f"repair shard {shard} failed with exit status {result.returncode}: {log_path}")
            print(f"Repair shard {shard} completed", flush=True)


if __name__ == "__main__":
    main()
