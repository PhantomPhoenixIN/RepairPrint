"""Audit whether corrected static vectors change hybrid repair examples."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, normalize
import torch
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v3/repair_selection_corrected"
MODEL = ROOT / "../DeltaCode/content/models/codebert-99d7ef814601faaf7bdc2f774ffa7dade4f4d828"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def cache_examples(directory):
    found = {}
    for file in (ROOT / directory).glob("*/*.parquet"):
        rows = pq.read_table(file, columns=["sample_id", "method", "sample", "example"]).to_pylist()
        selected = [row for row in rows if row["method"] == "hybrid" and row["sample"] == 0]
        if len(selected) != 1 or selected[0]["sample_id"] in found:
            raise AssertionError(f"invalid hybrid cache {file}")
        found[selected[0]["sample_id"]] = selected[0]["example"]
    return found


torch.set_num_threads(1)
if torch.cuda.device_count() != 1:
    raise RuntimeError("one reserved GPU required")
DEVICE = torch.device("cuda:0")
records = pq.read_table(ROOT / "data/processed/public/records.parquet").to_pylist()
old = pq.read_table(ROOT / "data/processed_v2/public/features.parquet", columns=["sample_id", "normalized"]).to_pylist()
new = pq.read_table(ROOT / "data/processed_v3/public/features.parquet", columns=["sample_id", "normalized"]).to_pylist()
if not ([r["sample_id"] for r in records] == [r["sample_id"] for r in old] == [r["sample_id"] for r in new]):
    raise AssertionError("feature identities differ")
old_features = {row["sample_id"]: row["normalized"] for row in old}
new_features = {row["sample_id"]: row["normalized"] for row in new}
grouped = {row["sample_id"]: row for row in records if row["dataset_id"] == "humanevalfix"}
archive = [row for row in records if row["dataset_id"] == "debugbench" and row["fixed_code"]
           and row["buggy_code"] != row["fixed_code"]
           and len(row["fixed_code"]) + len(row["buggy_code"]) < 12000]


def design(features):
    raw = np.asarray([[float(value) if value is not None else np.nan
                       for value in features[row["sample_id"]].values()] for row in archive])
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    scale = StandardScaler()
    vectors = normalize(scale.fit_transform(impute.fit_transform(raw)))
    return impute, scale, vectors


old_impute, old_scale, old_archive = design(old_features)
new_impute, new_scale, new_archive = design(new_features)
receipt = json.loads((ROOT / "artifacts/jobs/public_codebert_512.json").read_text())
embeddings = {}
for path in Path(receipt["path"]).glob("*.npz"):
    if not path.stem.isdigit():
        continue
    with np.load(path, allow_pickle=False) as block:
        embeddings.update(zip(block["keys"].tolist(), block["vectors"]))
neural_archive = normalize(np.stack([embeddings[row["sample_id"]] for row in archive]))
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
encoder = AutoModel.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False,
                                    use_safetensors=True).to(DEVICE).half().eval()
python = [row for row in pq.read_table(ROOT / "data/processed/repair/verified.parquet").to_pylist()
          if row["eligible"]]
validated = {row["sample_id"] for line in (ROOT / "results/revision_v2/benchmark/validation.jsonl").read_text().splitlines()
             if (row := json.loads(line))["eligible"]}
multilingual = [dict(sample_id=row["sample_id"], language=row["language"], buggy=row["buggy_code"])
                for row in records if row["sample_id"] in validated]
baseline = {(r["cohort"], r["sample_id"]): r["v2_example"] for r in csv.DictReader(
    (ROOT / "results/revision_v2/repair_selection_corrected/hybrid_gpu_per_query.csv").open(newline=""))}
caches = {"python_qwen": cache_examples("cache/repair"),
          "multilingual_qwen": cache_examples("cache/revision_v2/repair"),
          "python_deepseek": cache_examples("cache/revision_v2/repair_deepseek")}
rows = []
for cohort, queries, cache in (("python_qwen", python, caches["python_qwen"]),
                               ("multilingual_qwen", multilingual, caches["multilingual_qwen"]),
                               ("python_deepseek", python, caches["python_deepseek"])):
    for query in queries:
        template = grouped[query["sample_id"]]
        eligible = np.asarray([i for i, item in enumerate(archive)
                               if item["language"] != query["language"]
                               and item["split_group_id"] != template["split_group_id"]
                               and digest(query["buggy"]) not in (item["source_hash"], item["fixed_hash"])
                               and (not template["normalized_source_hash"] or
                                    item["normalized_source_hash"] != template["normalized_source_hash"])], dtype=int)
        if not len(eligible):
            raise AssertionError("empty archive after query exclusions")
        tokens = tokenizer(query["buggy"], truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            hidden = encoder(**tokens).last_hidden_state.float()
            pooled = (hidden * tokens.attention_mask.unsqueeze(-1)).sum(1) / tokens.attention_mask.sum()
        neural = neural_archive[eligible] @ normalize(pooled.cpu().numpy())[0]
        selections = []
        for features, impute, scale, indexed in ((old_features, old_impute, old_scale, old_archive),
                                                  (new_features, new_impute, new_scale, new_archive)):
            raw = np.asarray([[value if value is not None else np.nan
                               for value in features[query["sample_id"]].values()]])
            static = indexed[eligible] @ normalize(scale.transform(impute.transform(raw)))[0]
            selected = int(eligible[np.argmax(neural + static)])
            selections.append(archive[selected]["sample_id"])
        before, after = selections
        replay = baseline.get((cohort, query["sample_id"])) == before
        rows.append(dict(cohort=cohort, sample_id=query["sample_id"], language=query["language"],
                         v2_example=before, v3_example=after, changed=int(before != after),
                         v2_selection_replay=int(replay)))
    print(cohort, sum(r["changed"] for r in rows if r["cohort"] == cohort), flush=True)
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "hybrid_gpu_per_query.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary = {cohort: {"queries": sum(r["cohort"] == cohort for r in rows),
                    "changed_hybrid_examples": sum(r["cohort"] == cohort and r["changed"] for r in rows),
                    "v2_replay_mismatches": sum(r["cohort"] == cohort and not r["v2_selection_replay"] for r in rows)}
           for cohort in caches}
(OUT / "hybrid_gpu_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
