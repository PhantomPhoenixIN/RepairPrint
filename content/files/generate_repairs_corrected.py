"""Generate only changed-example candidates under corrected v2 vectors."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, normalize
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

ABLATION_METHODS = ["none", "neutral_length", "normalized_pair", "buggy_only",
                    "fixed_only", "diff_only", "observations_only"]

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def main(shard, device_index=None):
    target_id = os.environ["REPAIRPRINT_TARGET_QUERY"]
    requested_methods = os.environ["REPAIRPRINT_CORRECTED_METHODS"].split(",")
    gpu_count = int(os.getenv("REPAIRPRINT_PBS_GPU_COUNT", "0"))
    if gpu_count not in (1, 2) or torch.cuda.device_count() != gpu_count:
        raise RuntimeError("visible GPUs must match the PBS reservation")
    device_index = shard if device_index is None else device_index
    torch.set_num_threads(1)
    torch.cuda.set_device(device_index)
    device = torch.device(f"cuda:{device_index}")
    stronger = os.getenv("REPAIRPRINT_STRONG_MODEL") == "1"
    config_path = Path("configs/experiments/repair_deepseek_v2.json" if stronger
                       else "configs/experiments/repair.json")
    config = json.loads(config_path.read_text())
    options = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(config["model_repository"], revision=config["model_revision"], **options)
    tok.padding_side = "left"
    generation = AutoModelForCausalLM.from_pretrained(config["model_repository"], revision=config["model_revision"],
                                                      torch_dtype=torch.float16, use_safetensors=True, **options).to(device).eval()
    root = Path("../DeltaCode/content/models/codebert-99d7ef814601faaf7bdc2f774ffa7dade4f4d828")
    encoder_tok = AutoTokenizer.from_pretrained(root, **options)
    encoder = AutoModel.from_pretrained(root, use_safetensors=True, **options).to(device).half().eval()
    source = pq.read_table("data/processed/public/records.parquet", filters=[("dataset_id", "=", "debugbench")]).to_pylist()
    feature_path = Path("data/processed_v2/public/features.parquet")
    feature_hash = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    features = {row["sample_id"]: row["normalized"] for row in pq.read_table(
        feature_path, columns=["normalized", "sample_id"]).to_pylist()}
    archive_receipt = json.loads(Path("artifacts/jobs/public_codebert_512.json").read_text())
    embeddings = {}
    for path in Path(archive_receipt["path"]).glob("*.npz"):
        if not path.stem.isdigit():
            continue
        with np.load(path, allow_pickle=False) as block:
            embeddings.update(zip(block["keys"].tolist(), block["vectors"]))
    grouped_queries = {row["sample_id"]: row for row in pq.read_table(
        "data/processed/public/records.parquet",
        columns=["sample_id", "split_group_id", "normalized_source_hash"],
        filters=[("dataset_id", "=", "humanevalfix")]).to_pylist()}
    archive = [r for r in source if r["fixed_code"] and r["buggy_code"] != r["fixed_code"]
               and len(r["fixed_code"]) + len(r["buggy_code"]) < 12000]
    revision_v2 = os.getenv("REPAIRPRINT_REVISION_V2") == "1"
    ablation = os.getenv("REPAIRPRINT_PROMPT_ABLATION") == "1"
    if sum((revision_v2, ablation, stronger)) > 1:
        raise ValueError("revision stages must use separate generation branches")
    methods = requested_methods
    allowed_methods = set(ABLATION_METHODS) - {"none"} if ablation else {"normalized", "hybrid"}
    if not methods or not set(methods) <= allowed_methods:
        raise ValueError("corrected generation requested an unsupported arm")
    revision_hash = hashlib.sha256(Path(__file__).read_bytes() + config_path.read_bytes()
                                   + feature_hash.encode()).hexdigest()
    if revision_v2:
        validated = {r["sample_id"] for line in Path("results/revision_v2/benchmark/validation.jsonl").read_text().splitlines()
                     if (r := json.loads(line))["eligible"]}
        query_source = [dict(sample_id=r["sample_id"], language=r["language"],
                             specification=r["specification"], buggy=r["buggy_code"], eligible=True)
                        for r in pq.read_table("data/processed/public/records.parquet",
                                               columns=["sample_id", "language", "specification", "buggy_code"],
                                               filters=[("dataset_id", "=", "humanevalfix")]).to_pylist()
                        if r["sample_id"] in validated]
    else:
        query_source = pq.read_table("data/processed/repair/verified.parquet",
                                     columns=["sample_id", "language", "specification", "buggy", "eligible"]).to_pylist()
    queries = [r for r in query_source if r["eligible"] and r["sample_id"] == target_id
               and r["sample_id"] in grouped_queries][shard::2]
    if (revision_v2 or ablation) and os.getenv("REPAIRPRINT_QUERY_LIMIT"):
        queries = queries[:int(os.environ["REPAIRPRINT_QUERY_LIMIT"])]
    if not queries or not archive:
        raise ValueError("empty eligible query subset or archive")
    lexical = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=40000)
    lexical_archive = lexical.fit_transform([r["buggy_code"] for r in archive])
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    scale = StandardScaler()
    static_archive = normalize(scale.fit_transform(impute.fit_transform(
        [[float(v) if v is not None else np.nan for v in features[r["sample_id"]].values()] for r in archive])))
    neural_archive = normalize(np.stack([embeddings[r["sample_id"]] for r in archive]))
    model_name = "deepseek" if stronger else "qwen"
    destination = Path("cache/revision_v2/repair_corrected") / model_name / target_id.replace("/", "_")
    if ablation:
        destination = destination / "ablation"
    elif methods == ["hybrid"]:
        destination = destination / "hybrid"
    destination = destination / str(shard)
    destination.mkdir(parents=True, exist_ok=True)

    def reserved(text, budget):
        ids = tok(text, add_special_tokens=False, truncation=True, max_length=budget).input_ids
        return tok.decode(ids, skip_special_tokens=True)

    demos = [reserved(f'Historical buggy implementation in {r["language"]}:\n{r["buggy_code"]}\n'
                      f'Historical corrected implementation:\n{r["fixed_code"]}', config["max_example_tokens"])
             for r in archive]
    started = time.monotonic()
    with torch.inference_mode():
        for ordinal, query in enumerate(queries):
            cache = destination / f"{ordinal:06d}.parquet"
            template = grouped_queries[query["sample_id"]]
            eligible = np.asarray([i for i, row in enumerate(archive)
                                   if row["language"] != query["language"]
                                   and row["split_group_id"] != template["split_group_id"]
                                   and digest(query["buggy"]) not in (row["source_hash"], row["fixed_hash"])
                                   and (not template["normalized_source_hash"] or
                                        row["normalized_source_hash"] != template["normalized_source_hash"])], dtype=int)
            if not len(eligible):
                raise RuntimeError("empty matched cross-language archive")
            if cache.is_file():
                fields = ["sample_id", "method", "sample", "revision_hash"]
                previous = pq.read_table(cache, columns=fields).to_pylist()
                if {(r["sample_id"], r["method"], r["sample"]) for r in previous} == {
                        (query["sample_id"], method, n) for method in methods
                        for n in range(config["candidate_count"])} and all(
                            r["revision_hash"] == revision_hash for r in previous):
                    continue
            inputs = encoder_tok(query["buggy"], truncation=True, max_length=512, return_tensors="pt").to(device)
            hidden = encoder(**inputs).last_hidden_state.float()
            pooled = (hidden * inputs.attention_mask.unsqueeze(-1)).sum(1) / inputs.attention_mask.sum()
            neural = neural_archive[eligible] @ normalize(pooled.cpu().numpy())[0]
            lexical_score = (lexical_archive[eligible] @ lexical.transform([query["buggy"]]).T).toarray().ravel()
            raw = np.asarray([[v if v is not None else np.nan for v in features[query["sample_id"]].values()]])
            fingerprint = normalize(scale.transform(impute.transform(raw)))[0]
            static_score = static_archive[eligible] @ fingerprint
            def best(score):
                return int(eligible[np.argmax(score)])
            seed = config["generation_seed"] + int(digest(query["sample_id"])[:8], 16)
            rng = np.random.default_rng(seed)
            selected = {"none": None, "random": int(rng.choice(eligible)), "lexical": best(lexical_score),
                        "neural": best(neural), "normalized": best(static_score),
                        "hybrid": best(neural + static_score)}
            raw_query_context = f'Task specification:\n{query["specification"]}\nBuggy {query["language"]} source:\n{query["buggy"]}'
            raw_query_tokens = len(tok(raw_query_context, add_special_tokens=False).input_ids)
            query_context = reserved(raw_query_context, config["max_query_tokens"])
            candidates = []
            for method in methods:
                example = selected["normalized"] if ablation and method != "none" else selected[method]
                prompt = (f'Repair the bug in this {query["language"]} program. Return the entire corrected source '
                          'file, preserving the public entry point, with no explanation.\n\n')
                demonstration = ""
                if ablation and example is not None:
                    record = archive[example]
                    if method == "normalized_pair":
                        demonstration = demos[example]
                    elif method == "buggy_only":
                        demonstration = reserved(f'Historical buggy implementation in {record["language"]}:\n{record["buggy_code"]}', config["max_example_tokens"])
                    elif method == "fixed_only":
                        demonstration = reserved(f'Historical corrected implementation in {record["language"]}:\n{record["fixed_code"]}', config["max_example_tokens"])
                    elif method == "diff_only":
                        difference = ''.join(difflib.unified_diff(record["buggy_code"].splitlines(keepends=True),
                                                                  record["fixed_code"].splitlines(keepends=True), n=2))
                        demonstration = reserved(f'Historical source edit in {record["language"]}:\n{difference}', config["max_example_tokens"])
                    elif method == "observations_only":
                        observations = ', '.join(f'{key}={value}' for key, value in features[record["sample_id"]].items()
                                                 if value not in (None, 0))
                        demonstration = reserved(f'Source observations from a historical {record["language"]} program: {observations}', config["max_example_tokens"])
                    elif method == "neutral_length":
                        target_tokens = len(tok(demos[example], add_special_tokens=False).input_ids)
                        filler = ("Use the target task specification and target program only. " * (target_tokens // 8 + 20))
                        filler_ids = tok(filler, add_special_tokens=False).input_ids[:target_tokens]
                        demonstration = tok.decode(filler_ids, skip_special_tokens=True)
                elif example is not None:
                    demonstration = demos[example]
                if demonstration:
                    prompt += demonstration + "\n\n"
                prompt += query_context
                templated = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                    add_generation_prompt=True)
                model_input = tok(templated, add_special_tokens=False, return_tensors="pt").to(device)
                width = model_input.input_ids.shape[1]
                torch.manual_seed(seed)
                result = generation.generate(**model_input, max_new_tokens=config["max_output_tokens"], do_sample=True,
                                             temperature=config["temperature"], top_p=config["top_p"],
                                             num_return_sequences=config["candidate_count"], pad_token_id=tok.eos_token_id)
                for n, result_ids in enumerate(result[:, width:]):
                    code = tok.decode(result_ids, skip_special_tokens=True).strip()
                    if code.startswith("```"):
                        code = code.split("\n", 1)[-1].split("```", 1)[0].strip()
                        if query["language"] == "python":
                            code += "\n"
                    candidate = dict(sample_id=query["sample_id"], method=method, sample=n, seed=seed,
                                     example=archive[example]["sample_id"] if example is not None and method != "neutral_length" else None,
                                     prompt_tokens=width, tokens=int(result_ids.ne(tok.eos_token_id).sum()), code=code)
                    candidate.update(revision_hash=revision_hash, raw_query_tokens=raw_query_tokens,
                                     query_truncated=int(raw_query_tokens > config["max_query_tokens"]),
                                     demonstration_tokens=len(tok(demonstration, add_special_tokens=False).input_ids))
                    candidates.append(candidate)
            temp = cache.with_suffix(".tmp")
            pq.write_table(pa.Table.from_pylist(candidates), temp)
            temp.replace(cache)
            print("committed", ordinal, query["sample_id"], flush=True)
    directory = Path("artifacts/jobs")
    receipt = directory / f"repair_corrected_{model_name}_{target_id.replace('/', '_')}_{shard}.json"
    temp = receipt.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(shard=shard, tasks=len(queries), seconds=time.monotonic() - started,
                                    paths=str(destination), gpu=torch.cuda.get_device_name(),
                                    peak_gpu_bytes=torch.cuda.max_memory_allocated(device),
                                    model_revision=config["model_revision"], revision_v2=revision_v2,
                                    prompt_ablation=ablation, stronger_model=stronger, revision_hash=revision_hash,
                                    query_limit=os.getenv("REPAIRPRINT_QUERY_LIMIT"),
                                    target_id=target_id, corrected_methods=methods,
                                    feature_sha256=feature_hash)) + "\n")
    temp.replace(receipt)

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("shard", type=int, choices=(0, 1))
    cli.add_argument("--device-index", type=int, choices=(0, 1))
    args = cli.parse_args()
    main(args.shard, args.device_index)
