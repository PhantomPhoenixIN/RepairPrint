"""Pinned Defects4J Lang historical source-pair coverage study."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

from repairprint.representation import extract


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "data/external/defects4j/framework/projects/Lang"
REPO = ROOT / "data/external/commons_lang_upstream"
OUT = ROOT / "results/revision_v2/external"


def source(commit, path):
    result = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{path}"],
                            capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"git show {commit}:{path}: {result.stderr.decode(errors='replace')[:300]}")
    return result.stdout.decode(errors="replace")


def one(job):
    bug, path, before_commit, after_commit = job
    before, after = source(before_commit, path), source(after_commit, path)
    a, b = extract(before, "java")[0], extract(after, "java")[0]
    comparable = [k for k in a if a[k] is not None and b[k] is not None]
    changed = [k for k in comparable if a[k] != b[k]]
    return dict(dataset="Defects4J", project="Lang", bug_id=bug, relative_path=path,
                buggy_commit=before_commit, fixed_commit=after_commit,
                buggy_sha256=hashlib.sha256(before.encode()).hexdigest(),
                fixed_sha256=hashlib.sha256(after.encode()).hexdigest(),
                buggy_bytes=len(before.encode()), fixed_bytes=len(after.encode()),
                buggy_parser_error=a["parser_error"], fixed_parser_error=b["parser_error"],
                comparable_coordinates=len(comparable), changed_coordinates=len(changed),
                exact_vector_collision=int(a == b), changed_coordinate_names=";".join(changed),
                execution_reproduced=0)


def main():
    with (PROJECT / "active-bugs.csv").open(newline="") as handle:
        bugs = sorted(csv.DictReader(handle), key=lambda row: int(row["bug.id"]))[:12]
    jobs = []
    for bug in bugs:
        patch = (PROJECT / "patches" / f"{bug['bug.id']}.src.patch").read_text()
        files = re.findall(r"^diff --git a/(.*?) b/(.*?)$", patch, re.M)
        for left, right in files:
            if left == right and left.endswith(".java"):
                jobs.append((bug["bug.id"], left, bug["revision.id.buggy"], bug["revision.id.fixed"]))
    if not jobs:
        raise AssertionError("no changed Java source files")
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, jobs))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "defects4j_lang_source_pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"bugs": len({r["bug_id"] for r in rows}), "changed_files": len(rows),
                      "exact_collisions": sum(r["exact_vector_collision"] for r in rows),
                      "buggy_parse_errors": sum(r["buggy_parser_error"] for r in rows),
                      "fixed_parse_errors": sum(r["fixed_parser_error"] for r in rows)}, indent=2))


if __name__ == "__main__":
    main()
