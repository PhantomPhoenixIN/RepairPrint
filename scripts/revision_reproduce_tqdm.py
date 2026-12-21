"""Run fixed-revision BugsInPy tqdm regression tests on buggy and fixed commits."""

import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/external/BugsInPy/projects/tqdm/bugs"
REPO = ROOT / "data/external/tqdm_upstream"
WORK = ROOT / "cache/historical_tests/tqdm"
PYTHON = ROOT / "cache/historical_tests/py36/bin/python"
OUT = ROOT / "results/revision_v3/external"
OUT.mkdir(parents=True, exist_ok=True)


def info(path):
    return dict(re.findall(r'^([a-z_]+)="([^"]*)"$', path.read_text(), re.M))


def checkout(commit, destination):
    if (destination / "tqdm/__init__.py").exists():
        return
    destination.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "-c", "gc.auto=0", "-C", str(REPO), "archive", commit],
                             capture_output=True, timeout=120, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            resolved = (destination / member.name).resolve()
            if not resolved.is_relative_to(destination.resolve()):
                raise ValueError("unsafe archive path")
        tar.extractall(destination)


def run(root, selector):
    environment = dict(os.environ, PYTHONPATH=str(root))
    try:
        result = subprocess.run([str(PYTHON), "-m", "pytest", "-q", selector,
                                 "-p", "no:cacheprovider"], cwd=root, env=environment,
                                capture_output=True, text=True, timeout=120)
        output = result.stdout + result.stderr
        return result.returncode, output[-5000:]
    except subprocess.TimeoutExpired:
        return 124, "timeout after 120 seconds"


rows = []
for folder in sorted(BENCH.iterdir(), key=lambda path: int(path.name)):
    metadata = info(folder / "bug.info")
    bug = folder.name
    buggy = WORK / ("bug" + bug) / "buggy"
    fixed = WORK / ("bug" + bug) / "fixed"
    checkout(metadata["buggy_commit_id"], buggy)
    checkout(metadata["fixed_commit_id"], fixed)
    selectors = []
    for line in (folder / "run_test.sh").read_text().splitlines():
        match = re.fullmatch(r"python3 -m pytest ([\w/.-]+\.py::[\w-]+)", line.strip())
        if not match:
            raise ValueError("unexpected test command: " + line)
        selectors.append(match.group(1))
    for selector in selectors:
        relative_test = selector.split("::", 1)[0]
        source_test = fixed / relative_test
        destination_test = buggy / relative_test
        destination_test.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_test, destination_test)
        for revision, checkout_root in (("buggy", buggy), ("fixed", fixed)):
            exit_code, output = run(checkout_root, selector)
            rows.append(dict(bug_id=bug, revision=revision, selector=selector,
                             commit=metadata["buggy_commit_id"] if revision == "buggy" else metadata["fixed_commit_id"],
                             python_version="3.6", exit_code=exit_code,
                             passed=int(exit_code == 0), output_excerpt=json.dumps(output.replace("\r", ""))))
            print(bug, revision, selector, exit_code, flush=True)

with (OUT / "bugsinpy_tqdm_historical_tests.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL, escapechar="\\")
    writer.writeheader()
    writer.writerows(rows)
paired = []
for bug in sorted({r["bug_id"] for r in rows}, key=int):
    matching = [r for r in rows if r["bug_id"] == bug]
    selectors = sorted({r["selector"] for r in matching})
    reproduced = all(next(r for r in matching if r["selector"] == selector and r["revision"] == "buggy")["exit_code"] == 1
                     and next(r for r in matching if r["selector"] == selector and r["revision"] == "fixed")["exit_code"] == 0
                     for selector in selectors)
    paired.append(dict(bug_id=bug, selectors=len(selectors), reproduced=int(reproduced)))
summary = dict(bugs=len(paired), tests=len(rows), reproduced_bugs=sum(r["reproduced"] for r in paired),
               not_reproduced=[r["bug_id"] for r in paired if not r["reproduced"]],
               method="fixed-revision test file copied to archived buggy source; Python 3.6; per-selector 120-second timeout")
(OUT / "bugsinpy_tqdm_historical_tests.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
