"""Pin external benchmark metadata before any source or outcome analysis."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/external"
OUT.mkdir(parents=True, exist_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def info(path):
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip().strip('"')
    return result


rows = []
bugs = ROOT / "data/external/BugsInPy"
for path in sorted((bugs / "projects").glob("*/bugs/*/bug.info")):
    metadata = info(path)
    project = path.parents[2].name
    rows.append(dict(dataset="BugsInPy", dataset_revision=revision(bugs), language="python",
                     project=project, bug_id=path.parent.name, buggy_revision=metadata.get("buggy_commit_id", ""),
                     fixed_revision=metadata.get("fixed_commit_id", ""), metadata_sha256=sha(path),
                     metadata_path=str(path.relative_to(ROOT)), source_extracted=0, execution_reproduced=0))
d4j = ROOT / "data/external/defects4j"
for path in sorted((d4j / "framework/projects").glob("*/active-bugs.csv")):
    project = path.parent.name
    with path.open(newline="") as handle:
        for record in csv.DictReader(handle):
            rows.append(dict(dataset="Defects4J", dataset_revision=revision(d4j), language="java",
                             project=project, bug_id=record["bug.id"], buggy_revision=record["revision.id.buggy"],
                             fixed_revision=record["revision.id.fixed"], metadata_sha256=sha(path),
                             metadata_path=str(path.relative_to(ROOT)), source_extracted=0, execution_reproduced=0))
with (OUT / "benchmark_manifest.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps({"BugsInPy": sum(r["dataset"] == "BugsInPy" for r in rows),
                  "Defects4J": sum(r["dataset"] == "Defects4J" for r in rows),
                  "projects": {d: len({r["project"] for r in rows if r["dataset"] == d}) for d in ("BugsInPy", "Defects4J")}}, indent=2))
