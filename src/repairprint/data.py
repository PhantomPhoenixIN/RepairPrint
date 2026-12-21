"""Construct source/label records without running downloaded programs."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT.parents[1]
CODENET = HOME / "LIV/content/dataset/Project_CodeNet"
LLM = HOME / "LLMBugFix/content/datasets/merged_with_status.jsonl"
NEIGHBOR = ROOT.parent / "DeltaCode/content/datasets"
LANG = {"Python": "python", "Java": "java", "C": "c", "C++": "cpp", "python3": "python",
        "python": "python", "java": "java", "cpp": "cpp", "c": "c"}
SYMPTOMS = {"Accepted": "accepted", "Wrong Answer": "incorrect_output", "Compile Error": "compilation_failure",
            "Compilation Error": "compilation_failure", "Runtime Error": "runtime_failure",
            "Time Limit Exceeded": "timeout", "Memory Limit Exceeded": "memory_failure",
            "incorrect output": "incorrect_output", "compile error": "compilation_failure",
            "runtime error": "runtime_failure", "timeout": "timeout"}
SCHEMA = pa.schema([
    (key, pa.string()) for key in """sample_id dataset_id dataset_version original_record_id buggy_code
    fixed_code language project_id problem_id bug_id author_group_id trajectory_id generator_id
    generator_family repair_tool_id timestamp specification bug_report execution_status compilation_status
    runtime_status original_defect_category benchmark_category benchmark_subtype label_source behavioral_witness
    fault_location fault_location_provenance defect_origin source_hash fixed_hash normalized_source_hash
    pair_hash duplicate_group_id split_group_id license source_url repair_relation""".split()
] + [
    (key, pa.list_(pa.string())) for key in ("normalized_mechanism_labels", "normalized_obligation_labels", "repair_action_labels")
] + [
    ("mechanism_label_mask", pa.list_(pa.bool_())), ("label_provenance_tier", pa.int8()),
    ("behavioral_witness_available", pa.bool_()), ("repair_available", pa.bool_()),
])

def sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()

def atomic_json(file, value):
    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)

def parquet(file, rows, schema=None):
    tmp = file.with_suffix(file.suffix + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp, compression="zstd")
    tmp.replace(file)

def record(dataset_id, identifier, buggy, language, problem_id, fixed=None, **metadata):
    source_hash = sha(buggy)
    fixed_hash = sha(fixed) if fixed else None
    return dict(dataset_id=dataset_id, original_record_id=identifier, sample_id=f"{dataset_id}/{identifier}",
                buggy_code=buggy, fixed_code=fixed, language=language, problem_id=problem_id,
                source_hash=source_hash, fixed_hash=fixed_hash, repair_available=bool(fixed),
                pair_hash=sha(source_hash + fixed_hash) if fixed_hash else None,
                behavioral_witness_available=False, **metadata)

def humaneval():
    downloads = json.loads((ROOT / "data/manifests/downloads.json").read_text())
    for file in sorted((ROOT / "data/raw").glob("humanevalpack-*.parquet")):
        name = file.stem.split("-")[-1]
        for row in pq.read_table(file).to_pylist():
            # The benchmark assembles the public declaration with the solution body.
            before = row["declaration"] + row["buggy_solution"]
            after = row["declaration"] + row["canonical_solution"]
            yield record("humanevalfix", row["task_id"], before, name,
                         "humaneval:" + row["task_id"].split("/")[-1], after,
                         dataset_version=downloads[file.name]["revision"], specification=row["docstring"],
                         original_defect_category=row["bug_type"], benchmark_category=row["bug_type"],
                         execution_status=SYMPTOMS.get(row["failure_symptoms"]),
                         label_provenance_tier=3, label_source="HumanEvalFix published injected-bug category",
                         repair_relation="canonical_solution", defect_origin="controlled_injection",
                         source_url=downloads[file.name]["url"])

def debugbench():
    file = ROOT / "data/raw/DebugBench-default.parquet"
    downloads = json.loads((ROOT / "data/manifests/downloads.json").read_text())
    for index, row in enumerate(pq.read_table(file).to_pylist()):
        language = LANG.get(row["language"].lower())
        if not language:
            continue
        yield record("debugbench", str(index), row["buggy_code"], language,
                     "leetcode:" + str(row["slug"]), row["solution"],
                     dataset_version=downloads[file.name]["revision"], specification=row["question"],
                     original_defect_category=row["category"], benchmark_category=row["category"],
                     benchmark_subtype=row["subtype"], label_provenance_tier=3,
                     label_source="DebugBench published GPT-4-injected category",
                     repair_relation="original_solution", defect_origin="controlled_injection",
                     source_url=downloads[file.name]["url"])

def quixbugs():
    import subprocess
    path = NEIGHBOR / "QuixBugs"
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    for language, ext in (("python", "py"), ("java", "java")):
        for file in sorted((path / f"{language}_programs").glob(f"*.{ext}")):
            fixed = path / f"correct_{language}_programs" / file.name
            if fixed.exists() and file.read_bytes() != fixed.read_bytes():
                yield record("quixbugs", f"{language}/{file.stem}", file.read_text(), language,
                             "quixbugs:" + file.stem.casefold(), fixed.read_text(),
                             dataset_version=revision, repair_relation="upstream_corrected_version",
                             defect_origin="benchmark_algorithm", source_url="https://github.com/jkoppel/QuixBugs")

def codenet(limit, exclusions):
    metadata = sorted((CODENET / "metadata").glob("p[0-9]*.csv"), key=lambda p: sha(p.stem))
    cap = max(1, (limit + len(metadata) - 1) // len(metadata))
    for problem in metadata:
        with problem.open(newline="") as handle:
            trajectories = defaultdict(list)
            for row in csv.DictReader(handle):
                if row["language"] in LANG and row["user_id"] and row["date"].isdigit():
                    trajectories[row["user_id"], row["language"]].append(row)
        candidates = defaultdict(list)
        for trajectory in trajectories.values():
            trajectory.sort(key=lambda row: int(row["date"]))
            dates = Counter(row["date"] for row in trajectory)
            for idx, row in enumerate(trajectory):
                status = SYMPTOMS.get(row["status"])
                if not status:
                    continue
                after = trajectory[idx + 1] if idx + 1 < len(trajectory) else None
                if after and (dates[row["date"]] != 1 or dates[after["date"]] != 1
                              or after["status"] != "Accepted" or status == "accepted"):
                    after = None
                candidates[row["language"], status].append((row, after, status))
        for population in candidates.values():
            population.sort(key=lambda item: (item[1] is None, sha(item[0]["submission_id"])))
        ranked = sorted(((rank, sha(before["submission_id"]), before, after, status)
                         for population in candidates.values()
                         for rank, (before, after, status) in enumerate(population)))
        taken = 0
        for _, _, row, after, status in ranked:
            if taken >= cap:
                break
            def source(metadata):
                return (CODENET / "data" / metadata["problem_id"] / metadata["language"] /
                        (metadata["submission_id"] + "." + metadata["filename_ext"])).read_text()
            try:
                buggy, fixed = source(row), source(after) if after else None
            except (OSError, UnicodeError):
                exclusions["codenet_source_unreadable"] += 1
                continue
            if not buggy.strip() or max(len(buggy), len(fixed or "")) > 18000:
                exclusions["codenet_source_size"] += 1
                continue
            taken += 1
            yield record("codenet", row["submission_id"], buggy, LANG[row["language"]],
                         f"codenet:{problem.stem}", fixed, dataset_version="2020 local archive",
                         license="CodeNet upstream terms", execution_status=status,
                         original_defect_category=row["status"], label_provenance_tier=5,
                         label_source="CodeNet submission metadata", defect_origin="human_submission",
                         author_group_id=row["user_id"], timestamp=row["date"],
                         trajectory_id=f'{problem.stem}/{row["language"]}/{row["user_id"]}',
                         repair_relation="consecutive_to_accepted" if fixed else None,
                         source_url="https://github.com/IBM/Project_CodeNet")

def llmbugfix(eligible_problems, exclusions, limit):
    strata = defaultdict(list)
    with LLM.open() as handle:
        for line in handle:
            row = json.loads(line)
            problem = "codenet:" + row["problem_id"]
            code = row["llm_output_clean"]
            language = LANG.get(row["target_language"])
            if problem not in eligible_problems or not language or not code or len(code) > 18000:
                exclusions["llmbugfix_outside_joint_support_or_source_size"] += 1
                continue
            if not row["generation_model"]:
                exclusions["llmbugfix_unknown_generator"] += 1
                continue
            key = (problem, language, row["generation_model"], row["status"])
            bucket = strata[key]
            if len(bucket) < limit:
                bucket.append(row)
    for (problem, language, generator, status), population in strata.items():
        for row in population:
            yield record("llmbugfix", row["sample_id"], row["llm_output_clean"], language, problem,
                         dataset_version="local merged_with_status", execution_status=SYMPTOMS.get(status),
                         original_defect_category=status, generator_id=generator, generator_family=generator,
                         label_source="local LLMBugFix status, judge provenance pending",
                         label_provenance_tier=5, defect_origin="llm_generation")
