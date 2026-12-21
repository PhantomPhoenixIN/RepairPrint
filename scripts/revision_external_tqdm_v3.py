"""Extract source-only observations from nine pinned real BugsInPy tqdm fixes."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

from repairprint.representation_v3 import extract


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/external/BugsInPy/projects/tqdm/bugs"
REPO = ROOT / "data/external/tqdm_upstream"
OUT = ROOT / "results/revision_v3/external"


def info(path):
    return dict(re.findall(r'^([a-z_]+)="([^"]*)"$', path.read_text(), re.M))


def source(commit, path):
    result = subprocess.run(["git", "-c", "gc.auto=0", "-C", str(REPO), "show", f"{commit}:{path}"],
                            capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"git show {commit}:{path}: {result.stderr.decode(errors='replace')[:300]}")
    return result.stdout.decode(errors="replace")


NOT_REPRODUCED = set(json.loads((OUT / "bugsinpy_tqdm_historical_tests.json").read_text())["not_reproduced"])

def one(job):
    bug, path, metadata = job
    before = source(metadata["buggy_commit_id"], path)
    after = source(metadata["fixed_commit_id"], path)
    a = extract(before, "python")[0]
    b = extract(after, "python")[0]
    comparable = [k for k in a if a[k] is not None and b[k] is not None]
    changed = [k for k in comparable if a[k] != b[k]]
    return dict(dataset="BugsInPy", project="tqdm", bug_id=bug, relative_path=path,
                buggy_commit=metadata["buggy_commit_id"], fixed_commit=metadata["fixed_commit_id"],
                buggy_sha256=hashlib.sha256(before.encode()).hexdigest(),
                fixed_sha256=hashlib.sha256(after.encode()).hexdigest(),
                buggy_bytes=len(before.encode()), fixed_bytes=len(after.encode()),
                buggy_parser_error=a["parser_error"], fixed_parser_error=b["parser_error"],
                comparable_coordinates=len(comparable), changed_coordinates=len(changed),
                exact_vector_collision=int(a == b), changed_coordinate_names=";".join(changed),
                execution_reproduced=int(bug not in NOT_REPRODUCED))


def main():
    jobs = []
    for folder in sorted(BENCH.iterdir(), key=lambda p: int(p.name)):
        metadata = info(folder / "bug.info")
        patch = (folder / "bug_patch.txt").read_text()
        files = re.findall(r"^diff --git a/(.*?) b/(.*?)$", patch, re.M)
        for left, right in files:
            if left == right and left.endswith(".py"):
                jobs.append((folder.name, left, metadata))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, jobs))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "bugsinpy_tqdm_source_pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"bugs": len({r["bug_id"] for r in rows}), "changed_files": len(rows),
                      "exact_collisions": sum(r["exact_vector_collision"] for r in rows),
                      "buggy_parse_errors": sum(r["buggy_parser_error"] for r in rows),
                      "fixed_parse_errors": sum(r["fixed_parser_error"] for r in rows)}, indent=2))


if __name__ == "__main__":
    main()
