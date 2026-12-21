"""Pin the reserved GPU for the v2 pilot before invoking the model environment."""

from contextlib import ExitStack
import os
import subprocess

from deltacode.pbs import lock_idle_gpu


def main():
    with ExitStack() as locks:
        # PBS reserves a GPU count but does not set CUDA_VISIBLE_DEVICES here.
        # Driver-only allocations exceed the old 16 MiB idle threshold.
        device = lock_idle_gpu(locks, min_free_mib=28000)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        shard = env["REPAIRPRINT_SHARD"]
        command = ["/home/swaminathanj/research_artifacts/NameSem/env/bin/python",
                   "content/files/generate_repairs.py", shard, "--device-index", "0"]
        print("reserved GPU", device, "shard", shard, flush=True)
        raise SystemExit(subprocess.run(command, env=env).returncode)


if __name__ == "__main__":
    main()
