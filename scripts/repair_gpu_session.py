"""Run repair generation, release CPU scoring, and accept follow-up GPU scripts."""
from contextlib import ExitStack
import os
from pathlib import Path
import re
import subprocess
import time

from deltacode.pbs import lock_idle_gpu


def assigned_device(locks):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if re.fullmatch(r"(?:\d+|GPU-[\da-fA-F-]+)", visible):
        return visible
    gpu_file = os.environ.get("PBS_GPUFILE")
    if gpu_file:
        lines = Path(gpu_file).read_text().splitlines()
        match = re.search(r"-gpu(\d+)$", lines[0]) if len(lines) == 1 else None
        if match:
            return match.group(1)
    return lock_idle_gpu(locks)


def run_session(device):
    job_id = os.environ["PBS_JOBID"]
    scoring_job = os.environ["RP_SCORING_JOB"]
    session = Path("artifacts/gpu_sessions") / job_id
    session.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    generation_env = dict(
        environment, REPAIRPRINT_PBS_GPU_COUNT="1", HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
    )
    python = "/home/swaminathanj/research_artifacts/NameSem/env/bin/python"
    generation_succeeded = True
    for shard in (0, 1):
        with Path(f"logs/generate.{shard}.{job_id}.log").open("w") as log:
            result = subprocess.run(
                [python, "content/files/generate_repairs.py", str(shard), "--device-index", "0"],
                env=generation_env, stdout=log, stderr=subprocess.STDOUT,
            )
        (session / f"shard_{shard}_exit_status").write_text(f"{result.returncode}\n")
        generation_succeeded &= result.returncode == 0

    if generation_succeeded:
        print("Both repair shards completed successfully.", flush=True)
    else:
        print("Repair generation failed. CPU scoring remains held. GPU session remains open.", flush=True)
    pending = session / "next.sh"
    (session / "ready").touch()
    scoring_released = False
    while not (session / "all_gpu_work_complete").exists():
        if generation_succeeded and not scoring_released:
            scoring_released = subprocess.run(["/opt/pbs/bin/qrls", scoring_job]).returncode == 0
        if pending.is_file():
            run_dir = session / str(time.time_ns())
            run_dir.mkdir()
            script = pending.rename(run_dir / "run.sh")
            with (run_dir / "output.log").open("w") as log:
                result = subprocess.run(["bash", str(script)], env=environment,
                                        stdout=log, stderr=subprocess.STDOUT)
            (run_dir / "exit_status").write_text(f"{result.returncode}\n")
        time.sleep(15)


if __name__ == "__main__":
    with ExitStack() as locks:
        run_session(assigned_device(locks))
