import json
import os
from pathlib import Path
import subprocess

directory = Path("artifacts/environment")
directory.mkdir(parents=True, exist_ok=True)
for section, commands in {
    "hardware": ["uname -a", "lscpu", "nproc", "free -h", "df -h .", "nvidia-smi", "pbsnodes -aSj"],
    "software": ["cat /etc/os-release", "python --version", "git --version",
                 "which git-lfs curl wget unzip tar gcc g++ clang make cmake pkg-config java mvn gradle perl sqlite3 node npm pdflatex bwrap apptainer",
                 ".venv/bin/python -m pip freeze", ".venv/bin/python -m pip check"],
    "resource_limits": ["cat /proc/self/cgroup", "qstat -Q cpuq gpuq", "unshare -Urn true"],
}.items():
    info = {}
    for command in commands:
        try:
            outcome = subprocess.run(command.split(), capture_output=True, text=True, timeout=15)
            info[command] = dict(stdout=outcome.stdout, stderr=outcome.stderr, exit_code=outcome.returncode)
        except (FileNotFoundError, subprocess.TimeoutExpired) as error:
            info[command] = {"error": str(error)}
    if section == "resource_limits":
        info["affinity"] = sorted(os.sched_getaffinity(0))
        info["environment"] = {key: os.getenv(key) for key in ("PBS_JOBID", "CUDA_VISIBLE_DEVICES", "PBS_GPUFILE")}
    (directory / f"{section}.json").write_text(json.dumps(info, indent=2) + "\n")
