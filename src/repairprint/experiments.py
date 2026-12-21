"""Grouped source probes and archive retrieval with independent relevance labels."""
from collections import defaultdict
import json
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import hstack
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, normalize

from .cohort import csv_file
from .data import ROOT, atomic_json, parquet, sha
from .representation import FAMILIES

META = ("sample_id", "dataset_id", "language", "problem_id", "split_group_id",
        "benchmark_category", "benchmark_subtype", "execution_status", "specification",
        "source_hash", "normalized_source_hash", "pair_hash", "generator_id", "repair_available")

def load(cohort):
    root = ROOT / "data/processed" / cohort
    records = pq.read_table(root / "records.parquet", columns=list(META)).to_pylist()
    features = pq.read_table(root / "features.parquet").to_pylist()
    if [row["sample_id"] for row in records] != [row["sample_id"] for row in features]:
        raise ValueError("Feature and metadata identities differ")
    return records, features

def save(path, rows):
    if rows:
        csv_file(path, tuple(rows[0]), rows)

def matrix(rows, names, field):
    return np.asarray([[(row[field] or {}).get(name) for name in names] for row in rows], dtype=float)

def choose(matrix, threshold, cap):
    available = np.isfinite(matrix)
    counts = available.sum(axis=0)
    keep = [i for i, count in enumerate(counts) if count > 1 and np.ptp(matrix[available[:, i], i]) > 0]
    if not keep:
        return []
    filled = np.where(available[:, keep], matrix[:, keep], np.nanmedian(matrix[:, keep], axis=0))
    correlation = np.atleast_2d(np.corrcoef(filled, rowvar=False))
    picked = []
    for i in sorted(range(len(keep)), key=lambda i: (-counts[keep[i]], keep[i])):
        if all(abs(correlation[i, j]) < threshold for j in picked):
            picked.append(i)
            if len(picked) >= cap:
                break
    return [keep[i] for i in picked]

def dense(train, test):
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    scale = StandardScaler()
    return scale.fit_transform(impute.fit_transform(train)), scale.transform(impute.transform(test))

def split(groups, seed):
    return next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(groups, groups=groups))

def audit(records, train, test):
    for key in ("sample_id", "problem_id", "split_group_id", "source_hash", "normalized_source_hash", "pair_hash"):
        if {records[i][key] for i in train if records[i][key]} & {records[i][key] for i in test if records[i][key]}:
            raise ValueError(f"split leakage in {key}")

def designs(rows, records, train, test, protocol, seed, config, public):
    names = list(FAMILIES)
    static = matrix(rows, names, "normalized")
    selected = choose(static[train], config["correlation_threshold"], config["maximum_features"])
    def design(data, indices):
        return dense(data[train][:, indices], data[test][:, indices])
    base = design(static, selected)
    yield "normalized", base, [names[i] for i in selected]
    lexical = TfidfVectorizer(analyzer=lambda tokens: tokens, min_df=2, max_features=30000, sublinear_tf=True)
    yield "token_tfidf", (lexical.fit_transform([rows[i]["tokens"] for i in train]),
                          lexical.transform([rows[i]["tokens"] for i in test])), []
    if protocol != "grouped":
        return
    yield "prior", (np.zeros((len(train), 1)), np.zeros((len(test), 1))), []
    surface = matrix(rows, ("code_chars", "code_lines", "token_count"), "surface")
    yield "surface", dense(surface[train], surface[test]), []
    yield "normalized_full", dense(static[train], static[test]), names
    raw = DictVectorizer()
    raw_fit = (raw.fit_transform([json.loads(rows[i]["raw"]) for i in train]),
               raw.transform([json.loads(rows[i]["raw"]) for i in test]))
    yield "raw_ast", raw_fit, []
    if public:
        yield "normalized_and_raw", tuple(hstack((a, b), format="csr") for a, b in zip(base, raw_fit)), []
        spec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000)
        specs = spec.fit_transform([records[i]["specification"] for i in train]), spec.transform([records[i]["specification"] for i in test])
        yield "static_and_spec", tuple(hstack((a, b), format="csr") for a, b in zip(base, specs)), []
        yield "retrospective_delta_only", design(matrix(rows, names, "delta"), selected), [names[i] for i in selected]
        for family in sorted(set(FAMILIES.values())):
            retained = [i for i in selected if FAMILIES[names[i]] != family]
            if 0 < len(retained) < len(selected):
                yield f"without_{family}", design(static, retained), [names[i] for i in retained]
        if seed in config["seeds"][:3]:
            for probe in selected:
                retained = [i for i in selected if i != probe]
                yield f"without_probe_{names[probe]}", design(static, retained), [names[i] for i in retained]

def bootstrap(a, b, labels, replicates):
    groups = defaultdict(list)
    for index, (left, right) in enumerate(zip(a, b, strict=True)):
        if left["sample_id"] != right["sample_id"] or left["label"] != right["label"]:
            raise ValueError("unpaired comparison")
        groups[left["group"]].append(index)
    def chunks(rows):
        return np.stack([confusion_matrix([rows[i]["label"] for i in subset],
                                          [rows[i]["prediction"] for i in subset], labels=labels)
                         for subset in groups.values()])
    def macro(counts):
        total = counts.sum(axis=0) + counts.sum(axis=1)
        return np.divide(2 * counts.diagonal(), total, out=np.zeros(len(total)), where=total != 0).mean()
    a_chunks, b_chunks = chunks(a), chunks(b)
    rng = np.random.default_rng(2026)
    differences = []
    for _ in range(replicates):
        idx = rng.integers(len(groups), size=len(groups))
        differences.append(macro(a_chunks[idx].sum(axis=0)) - macro(b_chunks[idx].sum(axis=0)))
    low, high = np.quantile(differences, [.025, .975])
    return dict(effect=macro(a_chunks.sum(axis=0)) - macro(b_chunks.sum(axis=0)),
                lower_95=low, upper_95=high, n_groups=len(groups), replicates=replicates)

def experiments(cohort, config):
    public = cohort == "public"
    source = "debugbench" if public else "codenet"
    output = ROOT / "results" / source
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records, rows = load(cohort)
    field = "benchmark_category" if public else "execution_status"
    eligible = [(record, row) for record, row in zip(records, rows) if record["dataset_id"] == source
                and record[field] and (not public or (record["repair_available"] and record["specification"]))]
    records, rows = map(list, zip(*eligible))
    target = np.asarray([row[field] for row in records])
    languages = np.asarray([row["language"] for row in records])
    labels = sorted(set(target))
    groups = np.asarray([row["split_group_id"] for row in records])
    partitions = [("grouped", seed, *split(groups, seed)) for seed in config["seeds"]]
    _, seed, tr, te = partitions[0]
    partitions.extend((f"lolo_b_{lang}", seed, tr[languages[tr] != lang], te[languages[te] == lang])
                      for lang in sorted(set(languages)))
    scores, predictions, selection, primary, splits = [], [], [], {}, []
    for protocol, seed, train, test in partitions:
        if not len(test) or len(set(target[train])) < 2:
            continue
        audit(records, train, test)
        for role, indices in (("train", train), ("test", test)):
            splits.extend(dict(protocol=protocol, seed=seed, role=role, sample_id=records[i]["sample_id"],
                               group=groups[i]) for i in indices)
        for name, design, features in designs(rows, records, train, test, protocol, seed, config, public):
            start = time.perf_counter()
            model = DummyClassifier(strategy="prior") if name == "prior" else LogisticRegression(max_iter=600)
            model.fit(design[0], target[train])
            guess = model.predict(design[1])
            p = np.zeros((len(test), len(labels)))
            p[:, [labels.index(value) for value in model.classes_]] = model.predict_proba(design[1])
            truth = np.eye(len(labels))[[labels.index(value) for value in target[test]]]
            score = dict(dataset=source, protocol=protocol, seed=seed, method=name, n_train=len(train),
                         n_test=len(test), features=design[0].shape[1], fit_predict_seconds=time.perf_counter() - start,
                         macro_f1=f1_score(target[test], guess, labels=labels, average="macro", zero_division=0),
                         micro_f1=f1_score(target[test], guess, average="micro"),
                         log_loss=log_loss(target[test], p, labels=labels),
                         brier=float(np.mean(np.sum((truth - p) ** 2, axis=1))))
            scores.append(score)
            pred = [dict(sample_id=records[i]["sample_id"], group=groups[i], language=languages[i],
                         label=target[i], prediction=value, probabilities=probs.tolist(),
                         method=name, seed=seed, protocol=protocol)
                    for i, value, probs in zip(test, guess, p)]
            predictions.extend(pred)
            if protocol == "grouped" and seed == config["seeds"][0]:
                primary[name] = pred
            selection.extend(dict(method=name, protocol=protocol, seed=seed, feature=feature) for feature in features)
            print(protocol, seed, name, score["macro_f1"], flush=True)
    contrasts = [dict(method=a, reference=b, endpoint="macro_f1",
                      **bootstrap(primary[a], primary[b], labels, config["bootstrap_replicates"]))
                 for a, b in (("normalized", "token_tfidf"), ("retrospective_delta_only", "normalized"))
                 if a in primary and b in primary]
    buckets = defaultdict(list)
    for record, row in zip(records, rows):
        buckets[sha(json.dumps(row["normalized"], sort_keys=True))].append((record["sample_id"], record[field]))
    collisions = [dict(hash=key, members=len(items), different_labels=len({label for _, label in items}),
                       examples=json.dumps(items)) for key, items in buckets.items() if len(items) > 1]
    for path, data in (("multiseed_results", scores), ("feature_selection", selection),
                       ("statistical_significance", contrasts), ("representation_collisions", collisions)):
        save(output / f"{path}.csv", data)
    parquet(output / "predictions.parquet", predictions)
    parquet(ROOT / "data/splits" / f"{source}.parquet", splits)
    atomic_json(output / "receipt.json", dict(n=len(records), analyses=len(scores), label_order=labels,
                                              seconds=time.perf_counter() - started,
                                              mixed_label_collisions=sum(row["different_labels"] > 1 for row in collisions)))

def rank_metrics(scores, relevant):
    order = np.argsort(-np.round(scores, 12), kind="stable")
    ranked = np.round(scores[order], 12)
    hit = relevant[order]
    total = hit.sum()
    ap = rr = 0.0
    recalls = {1: 0.0, 5: 0.0, 10: 0.0}
    prior = start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and ranked[end] == ranked[start]:
            end += 1
        positives = int(hit[start:end].sum())
        n = end - start
        if positives:
            no_hit = 1.0
            for index in range(n):
                position = start + index + 1
                expected_previous = index * (positives - 1) / (n - 1) if n > 1 else 0
                ap += (positives / n) * (prior + 1 + expected_previous) / position
                if prior == 0 and no_hit > 0:
                    first = no_hit * positives / (n - index)
                    no_hit = max(0.0, no_hit - first)
                    rr += first / position
                for k in recalls:
                    if position <= k:
                        recalls[k] += positives / n
        prior += positives
        start = end
    return dict(ap=ap / total, rr=rr, **{f"recall_at_{k}": value / total for k, value in recalls.items()})

def retrieval(cohort, config):
    if cohort != "public":
        raise ValueError("public retrieval cohorts required")
    records, rows = load(cohort)
    out = ROOT / "results/retrieval"
    out.mkdir(parents=True, exist_ok=True)
    scores, coverage = [], defaultdict(int)
    static = matrix(rows, list(FAMILIES), "normalized")
    for source, label in (("debugbench", "benchmark_subtype"), ("quixbugs", "problem_id")):
        population = np.asarray([i for i, row in enumerate(records) if row["dataset_id"] == source and row[label]])
        if source == "debugbench":
            train, test = split([records[i]["split_group_id"] for i in population], config["seeds"][0])
            archive, queries = population[train], population[test]
            fitting = archive
        else:
            archive = queries = population
            fitting = np.asarray([i for i, row in enumerate(records) if row["dataset_id"] == "debugbench"
                                  and row["split_group_id"] not in {records[j]["split_group_id"] for j in queries}])
        audit(records, fitting, queries)
        _, fingerprint = dense(static[fitting], static)
        fingerprint = normalize(fingerprint)
        lexical = TfidfVectorizer(analyzer=lambda tokens: tokens, min_df=2)
        lexical.fit([rows[i]["tokens"] for i in fitting])
        tfidf = lexical.transform([row["tokens"] for row in rows])
        for query in queries:
            row = records[query]
            pool = np.asarray([i for i in archive if records[i]["language"] != row["language"]
                               and records[i]["source_hash"] != row["source_hash"]], dtype=int)
            relevant = np.asarray([records[i][label] == row[label] for i in pool])
            coverage[source, "total"] += 1
            if not relevant.any():
                coverage[source, "zero_relevant"] += 1
                continue
            for method, similarity in (("random", np.zeros(len(pool))),
                                       ("normalized", fingerprint[pool] @ fingerprint[query]),
                                       ("token_tfidf", (tfidf[pool] @ tfidf[query].T).toarray().ravel())):
                scores.append(dict(dataset=source, query=row["sample_id"], group=row["split_group_id"],
                                   method=method, n_gallery=len(pool), n_relevant=int(relevant.sum()),
                                   **rank_metrics(similarity, relevant)))
    save(out / "per_query.csv", scores)
    grouped = defaultdict(list)
    for row in scores:
        grouped[row["dataset"], row["method"]].append(row)
    save(out / "cross_language_retrieval_results.csv",
         [dict(dataset=dataset, method=method, eligible_queries=len(items), total_queries=coverage[dataset, "total"],
               zero_relevant=coverage[dataset, "zero_relevant"],
               **{key: float(np.mean([item[key] for item in items]))
                  for key in ("ap", "rr", "recall_at_1", "recall_at_5", "recall_at_10")})
          for (dataset, method), items in sorted(grouped.items())])
    atomic_json(out / "receipt.json", {"scored_rows": len(scores)})
