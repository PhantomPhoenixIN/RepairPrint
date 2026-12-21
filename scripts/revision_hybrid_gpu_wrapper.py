"""Bind the full hybrid selection audit to one reserved GPU."""
from contextlib import ExitStack
import os
import subprocess
from deltacode.pbs import lock_idle_gpu

with ExitStack() as locks:
    device = lock_idle_gpu(locks, min_free_mib=12000)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    print('reserved GPU', device, flush=True)
    raise SystemExit(subprocess.run([
        '/home/swaminathanj/research_artifacts/NameSem/env/bin/python',
        'scripts/revision_hybrid_selection_gpu_v2.py'], env=env).returncode)
