"""Measure the actual worker environment without claiming unallocated GPUs."""
import importlib.metadata as metadata
import json
import logging
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]


def atomic_json(path, value):
    temporary = path.with_suffix(".part")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main():
    job_id = os.environ.get("PBS_JOBID", "local_cpu")
    folder = ROOT / "results/master_20261221/16_efficiency"
    folder.mkdir(parents=True, exist_ok=True)
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s RepairPrint_preflight pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / f"preflight_{job_id}.log")])
    log = logging.getLogger(__name__)
    started, start_utc = time.monotonic(), datetime.now(timezone.utc).isoformat()
    import torch
    available = torch.cuda.is_available()
    selected = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not selected or len(selected.split(",")) != 1:
        raise RuntimeError("Preflight must run in a worker with exactly one explicitly selected device")
    if not available:
        raise RuntimeError("Allocated worker has no usable CUDA device")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA visibility was not restricted to one worker device")
    torch.cuda.reset_peak_memory_stats()
    check = torch.ones(8, device="cuda:0")
    if check.sum().item() != 8:
        raise RuntimeError("CUDA arithmetic preflight failed")
    torch.cuda.synchronize()
    probes = {}
    for name, argv in {
        "gpus": ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
        "gpu_processes": ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
        "allocation": ["qstat", "-f", job_id],
    }.items():
        result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        # Avoid recording full qstat environment, which can contain unrelated account settings.
        stdout = result.stdout
        if name == "allocation":
            stdout = "\n".join(line for line in stdout.splitlines()
                               if any(field in line for field in ("job_state", "exec_vnode", "Resource_List.ngpus", "Resource_List.select", "Resource_List.ncpus", "Resource_List.mem")))
        probes[name] = dict(exit_code=result.returncode, stdout=stdout, stderr=result.stderr)
    packages = sorted((dict(name=dist.metadata["Name"], version=dist.version,
                           license=dist.metadata.get("License-Expression") or dist.metadata.get("License") or "unresolved")
                       for dist in metadata.distributions()), key=lambda row: row["name"].lower())
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = dict(status="Completed", pbs_job_id=job_id, hostname=platform.node(), python=sys.version,
                  python_executable=sys.executable, torch=torch.__version__, torch_cuda=torch.version.cuda,
                  selected_visible_device=selected, device_name=torch.cuda.get_device_name(0),
                  peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(),
                  cpu_affinity=sorted(os.sched_getaffinity(0)), host_meminfo=Path("/proc/meminfo").read_text(),
                  probes=probes, installed_packages=packages, start_utc=start_utc,
                  end_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic()-started,
                  parent_cpu_seconds=usage.ru_utime+usage.ru_stime, peak_host_rss_kib=usage.ru_maxrss,
                  processed_examples=0, generated_tokens=0, precision="float32 CUDA health check only",
                  allocation_scope="Reused shared one-GPU worker; all-device nvidia-smi inventory does not grant access to additional devices")
    output = folder / f"gpu_preflight_{job_id}.json"
    atomic_json(output, result)
    log.info("CUDA check passed selected=%s torch=%s cuda=%s output=%s RUN_STATUS=SUCCESS", selected, torch.__version__, torch.version.cuda, output)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        logging.getLogger(__name__).exception("RUN_STATUS=FAILED")
        raise
