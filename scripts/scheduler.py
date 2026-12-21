"""One CPU controller dispatches short exclusive GPU jobs and their CPU evaluations."""
import fcntl
import json
import logging
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "artifacts/scheduler_state.json"
LIVE = {"Q", "R", "H", "W", "S", "T", "E", "B", "M", "U"}

def command(*args):
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True, timeout=30)

def jobs():
    result = command("qstat", "-x", "-f", "-F", "json")
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return json.loads(result.stdout).get("Jobs", {})

def available():
    result = command("pbsnodes", "-aSj")
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    # GPU runner owns both GPUs and uses an exclusive host.
    return any(parts[1] == "free" and parts[2] == "0" and parts[8] == "2/2"
               for line in result.stdout.splitlines() if len(parts := line.split()) > 8)

def save(state):
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2) + "\n")
    temp.replace(STATE)

def launch(state, key, script, cohort, encoder, gpu, known):
    jobname = f"rpg_{cohort[0]}_{encoder[:8]}" if gpu else f"rpc_{cohort[0]}_{encoder[:8]}"
    for identifier, info in known.items():
        if info.get("Job_Name") == jobname and info.get("job_state") in LIVE:
            state[key] = {"id": identifier, "attempt": state.get(key, {}).get("attempt", 0) + 1}
            save(state)
            return
    attempt = state.get(key, {}).get("attempt", 0) + 1
    suffix = f"{time.time_ns()}.{attempt}"
    result = command("qsub", "-N", jobname, "-v", f"RP_COHORT={cohort},RP_ENCODER={encoder}",
                     "-o", str(ROOT / f"logs/{key}.{suffix}.out"),
                     "-e", str(ROOT / f"logs/{key}.{suffix}.err"), str(ROOT / "run_on_astra" / script))
    if result.returncode:
        logging.warning("qsub %s failed: %s", key, result.stderr.strip())
        return
    identifier = result.stdout.strip()
    if not re.fullmatch(r"\d+\.[\w.\-]+", identifier):
        raise ValueError(f"unexpected qsub response {identifier!r}")
    state[key] = {"id": identifier, "attempt": attempt}
    save(state)
    logging.info("submitted %s as %s", key, identifier)

def main():
    logging.basicConfig(filename=ROOT / "logs/scheduler.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    with STATE.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        models = tuple(json.loads((ROOT / "configs/experiments/encoders.json").read_text()))
        logging.info("controller startup %s %s", ROOT, models)
        while True:
            try:
                known = jobs()
                active_gpu = any(info.get("Job_Name", "").startswith("rpg_") and info.get("job_state") in LIVE
                                 for info in known.values())
                complete = True
                for cohort, source in (("public", "debugbench"), ("codenet", "codenet")):
                    for encoder in models:
                        prefix = f"{cohort}_{encoder}"
                        gpu, cpu = prefix + "_gpu", prefix + "_cpu"
                        data = ROOT / f"data/processed/{cohort}/receipt.json"
                        splits = ROOT / f"results/{source}/receipt.json"
                        gpu_ok = all((ROOT / f"artifacts/jobs/{prefix}_{length}.json").exists()
                                     for length in (256, 512))
                        done = (ROOT / f"results/encoders/{prefix}/receipt.json").exists()
                        if done:
                            continue
                        complete = False
                        if not data.exists():
                            continue
                        key = cpu if gpu_ok else gpu
                        existing = state.get(key, {})
                        if existing and known.get(existing["id"], {}).get("job_state") in LIVE:
                            continue
                        if existing.get("attempt", 0) >= 3:
                            continue
                        if gpu_ok and splits.exists():
                            launch(state, cpu, "encoder_evaluation.pbs", cohort, encoder, False, known)
                        elif not gpu_ok and not active_gpu and available():
                            launch(state, gpu, "frozen_encoder.pbs", cohort, encoder, True, known)
                            active_gpu = True
                if complete:
                    logging.info("all configured GPU/CPU pairs have receipts")
                    return
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
                logging.exception("controller poll failed")
            time.sleep(45)

if __name__ == "__main__":
    main()
