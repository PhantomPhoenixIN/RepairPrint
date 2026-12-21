"""Retrospective external cohorts. Keep repair-selected context outside static tests."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

import pyarrow.parquet as pq

from .cohort import observe
from .data import NEIGHBOR, ROOT, SCHEMA, atomic_json, parquet, record
from .experiments import save

def codeflaws():
    root = ROOT / "data/raw"
    metadata = json.loads((root / "codeflaws-commit.json").read_text())
    revision = metadata["sha"]
    with tarfile.open(root / "codeflaws-scripts.tar.gz") as scripts:
        name = f"codeflaws-{revision}/all-script/codeflaws-defect-detail-info.txt"
        raw = scripts.extractfile(name).read().decode()
    labels = {}
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) >= 2 and "-bug-" in fields[0]:
            labels[fields[0]] = fields[1:]
    with tarfile.open(root / "codeflaws.tar.gz") as archive:
        lookup = {}
        for item in archive:
            if item.isfile() and item.name.endswith(".c") and item.size <= 500_000:
                path = Path(item.name)
                lookup[path.parent.name, path.name] = archive.extractfile(item).read().decode("utf-8", "replace")
        for bug, tags in labels.items():
            task, before, after = bug.replace("-bug-", " ").split()[0], *bug.rsplit("-", 2)[-2:]
            items = [lookup.get((bug, f"{task}-{number}.c")) for number in (before, after)]
            if any(item is None for item in items):
                continue
            old, new = items
            row = record("codeflaws", bug, old, "c", "codeforces:" + task, new,
                         dataset_version=revision, label_provenance_tier=3,
                         original_defect_category=tags[0], benchmark_category=tags[0], bug_id=bug,
                         label_source="Codeflaws published patch-pattern classification",
                         repair_relation="upstream_accepted_submission", defect_origin="human_submission",
                         source_url="https://codeflaws.github.io/")
            yield row

def defects4j():
    source = ROOT.parent / "DeltaCode/results/defects4j_static/patches.parquet"
    for bug in pq.read_table(source).to_pylist():
        key = f'{bug["project"]}/{bug["bug"]}'
        for item in bug["files"]:
            yield record("defects4j_retrospective", f'{key}/{item["path"]}', item["before"], "java",
                         key, item["after"], dataset_version=bug["dataset_revision"],
                         bug_id=key, project_id=bug["project"], fault_location_provenance="developer_patch_selected_file",
                         repair_relation="developer_repair", defect_origin="human_software",
                         source_url="https://github.com/rjust/defects4j")

def bugsinpy_inventory():
    root = NEIGHBOR / "bugsinpy"
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    return [dict(project=path.parents[2].name, bug=path.parent.name, revision=revision,
                 patch_present=(path.parent / "bug_patch.txt").is_file(),
                 harness_present=(path.parent / "run_test.sh").is_file())
            for path in sorted(root.glob("projects/*/bugs/*/bug.info"))]

def run():
    path = ROOT / "results/external"
    path.mkdir(parents=True, exist_ok=True)
    stats, traces = [], []
    for source, loader in (("codeflaws", codeflaws), ("defects4j_retrospective", defects4j)):
        outputs = []
        for row in loader():
            info, fingerprint, _, _ = observe(row)
            outputs.append(info)
            traces.append(dict(sample_id=info["sample_id"], dataset=source, language=info["language"],
                               task=info["problem_id"], original_label=info.get("benchmark_category"),
                               changed_counts=sum(value not in (None, 0) for value in fingerprint["delta"].values()),
                               parser_error=fingerprint["normalized"]["parser_error"]))
        if not outputs:
            raise RuntimeError(f"no unpacked records for {source}")
        parquet(ROOT / "data/processed" / f"{source}.parquet", outputs, SCHEMA)
        stats.append(dict(dataset=source, source_file_records=len(outputs),
                          distinct_tasks=len({row["problem_id"] for row in outputs})))
    bugs = bugsinpy_inventory()
    save(path / "bugsinpy_inventory.csv", bugs)
    save(path / "dataset_statistics.csv", stats)
    save(path / "directional_observations.csv", traces)
    atomic_json(path / "receipt.json", {"cohorts": stats, "bugsinpy_inventory_records": len(bugs)})

if __name__ == "__main__":
    run()
