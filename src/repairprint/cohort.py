"""Acquisition-to-analysis boundary, normalized hash grouping, and feature export."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import time

import pyarrow.parquet as pq

from .data import (CODENET, ROOT, SCHEMA, atomic_json, codenet, debugbench,
                   humaneval, llmbugfix, parquet, quixbugs, sha)
from .dedup import near_pairs, shingle
from .representation import FAMILIES, REQUIRES, extract, retrospective

class Components:
    def __init__(self):
        self.parent = {}

    def root(self, key):
        parent = self.parent
        path = []
        while key in parent:
            path.append(key)
            key = parent[key]
        for item in path:
            parent[item] = key
        return key

    def link(self, left, right):
        left, right = sorted((self.root(left), self.root(right)))
        if left != right:
            self.parent[right] = left

def observe(row):
    features, tokens, normalized, raw, _ = extract(row["buggy_code"], row["language"])
    row["normalized_source_hash"] = sha(json.dumps(normalized)) if normalized else None
    fixed_alias, delta = None, {}
    if row["fixed_code"]:
        repaired, _, fixed_normalized, _, _ = extract(row["fixed_code"], row["language"])
        fixed_alias = sha(json.dumps(fixed_normalized)) if fixed_normalized else None
        delta = retrospective(features, repaired)
    surface = {"code_chars": len(row["buggy_code"]), "code_lines": row["buggy_code"].count("\n") + 1,
               "token_count": len(tokens)}
    signature = {"sample_id": row["sample_id"], "tokens": tokens, "surface": surface,
                 "normalized": features, "raw": json.dumps(raw, sort_keys=True),
                 "delta": delta or None}
    return row, signature, fixed_alias, normalized

def csv_file(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def inventory():
    fields = ("feature_id", "feature_name", "representation_setting", "feature_family",
              "computational_question", "formal_definition", "extraction_method",
              "supported_languages", "required_context", "value_range", "availability_policy",
              "known_limitations", "validation_status")
    rows = []
    for key, family in FAMILIES.items():
        rows.append(dict(feature_id=key, feature_name=key.replace("_", " "), representation_setting="static",
                         feature_family=family, computational_question=f"How often does the parser expose {key.replace('_', ' ')}?",
                         formal_definition=("maximum syntactic loop nesting" if key == "max_loop_depth" else
                                            "root has a parser error" if key == "parser_error" else
                                            "count of matching Tree-sitter nodes or operator sites"),
                         extraction_method="source traversal in representation.py",
                         supported_languages=" ".join(sorted(REQUIRES.get(key, ("python", "c", "cpp", "java")))),
                         required_context="complete supplied source", value_range="nonnegative integers",
                         availability_policy="null on unsupported language or parse error; validity survives recovery",
                         known_limitations="local grammar proxy; semantic validity and intention unresolved",
                         validation_status="see extractor_validation.csv for fixture coverage"))
    csv_file(ROOT / "artifacts/representation_inventory.csv", fields, rows)

def run(cohort, workers, maximum):
    start = time.perf_counter()
    output = ROOT / "data/processed" / cohort
    output.mkdir(parents=True, exist_ok=True)
    exclusions, counts, seen, unique, ids = Counter(), Counter(), {}, set(), set()
    groups = Components()
    if cohort == "codenet":
        for line in (CODENET / "derived/duplicates/identical_problem_clusters").read_text().splitlines():
            names = [f"codenet:{name.strip()}" for name in line.split(",") if name.strip()]
            for other in names[1:]:
                groups.link(names[0], other)
        rows = list(codenet(maximum, exclusions))
        rows.extend(llmbugfix({row["problem_id"] for row in rows}, exclusions, 5))
    else:
        rows = [*debugbench(), *humaneval(), *quixbugs()]
    annotations = defaultdict(lambda: (set(), set()))
    for row in rows:
        if row["dataset_id"] == "debugbench":
            key = (row["language"], row["source_hash"])
            annotations[key][0].add(row["benchmark_category"])
            annotations[key][1].add(row["benchmark_subtype"])
    extracted, normalized_sequences = [], []
    with (ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        observations = pool.map(observe, rows, chunksize=64) if pool else map(observe, rows)
        for row, signature, fixed_alias, normalized in observations:
            source = row["source_hash"]
            task = row["problem_id"]
            for kind, key in (("exact", source), ("exact", row["fixed_hash"]),
                              ("normalized", row["normalized_source_hash"]), ("normalized", fixed_alias)):
                if key:
                    groups.link(task, seen.setdefault((kind, key), task))
            identity = (row["dataset_id"], row["language"], source)
            if identity in unique:
                exclusions["exact_duplicate_within_dataset"] += 1
                continue
            if row["sample_id"] in ids:
                raise ValueError(f"duplicate sample ID {row['sample_id']}")
            if row["dataset_id"] == "debugbench":
                categories, subtypes = annotations[row["language"], source]
                if len(categories) > 1:
                    row["benchmark_category"] = None
                    exclusions["ambiguous_exact_duplicate_category"] += 1
                if len(subtypes) > 1:
                    row["benchmark_subtype"] = None
                    exclusions["ambiguous_exact_duplicate_subtype"] += 1
            ids.add(row["sample_id"])
            unique.add(identity)
            extracted.append((row, signature))
            if cohort == "public":
                normalized_sequences.append(normalized)
    near_count = 0
    overlap = Counter()
    if cohort == "public":
        for a, b in near_pairs([shingle(tokens) for tokens in normalized_sequences]):
            left, right = extracted[a][0], extracted[b][0]
            groups.link(left["problem_id"], right["problem_id"])
            near_count += 1
            overlap[tuple(sorted((left["dataset_id"], right["dataset_id"])))] += 1
        csv_file(ROOT / "data/manifests/dataset_overlap.csv", ("dataset_a", "dataset_b", "near_pairs"),
                 [dict(dataset_a=a, dataset_b=b, near_pairs=n) for (a, b), n in sorted(overlap.items())])
    for row, signature in extracted:
        row["split_group_id"] = groups.root(row["problem_id"])
        row["duplicate_group_id"] = row["normalized_source_hash"] or row["source_hash"]
        counts[row["dataset_id"], row["language"]] += 1
    parquet(output / "records.parquet", [row for row, _ in extracted], SCHEMA)
    # Use uniform struct keys even if the first record lacks a repair.
    parquet(output / "features.parquet", [features for _, features in extracted])
    csv_file(output / "dataset_statistics.csv", ("dataset", "language", "n"),
             [dict(dataset=d, language=l, n=n) for (d, l), n in sorted(counts.items())])
    atomic_json(output / "receipt.json", {"rows": len(extracted), "seconds": time.perf_counter() - start,
                                        "workers": workers, "exclusions": dict(exclusions),
                                        "near_duplicate_links": near_count,
                                        "task_components": len({row["split_group_id"] for row, _ in extracted})})
    print((output / "receipt.json").read_text(), flush=True)
