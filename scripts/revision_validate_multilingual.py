"""Resume-safe v2 validation of Java/C++ canonical and buggy benchmark programs."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import threading

from repairprint.repair_benchmark import tasks, verify
from repairprint.sandbox import preflight


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/benchmark"
JSONL = OUT / "validation.jsonl"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    preflight()
    cohort = [t for t in tasks() if t["language"] in {"java", "cpp"}]
    completed = {}
    if JSONL.exists():
        for line in JSONL.read_text().splitlines():
            row = json.loads(line)
            completed[row["sample_id"]] = row
    pending = [t for t in cohort if t["sample_id"] not in completed]
    lock = threading.Lock()

    def check(task):
        row = verify(task)
        compact = {k: row[k] for k in ("sample_id", "language", "task", "fixed_result", "buggy_result", "eligible")}
        with lock:
            with JSONL.open("a") as handle:
                handle.write(json.dumps(compact, sort_keys=True) + "\n")
                handle.flush()
            completed[compact["sample_id"]] = compact
            if len(completed) % 16 == 0:
                print("validated", len(completed), "of", len(cohort), flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, pending))
    counts = Counter((r["language"], r["fixed_result"], r["buggy_result"]) for r in completed.values())
    with (OUT / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("language", "fixed_result", "buggy_result", "count"))
        for (language, fixed, buggy), count in sorted(counts.items()):
            writer.writerow((language, fixed, buggy, count))
    print(json.dumps({"n": len(completed), "eligible": sum(r["eligible"] for r in completed.values()),
                      "counts": {"/".join(k): v for k, v in counts.items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
