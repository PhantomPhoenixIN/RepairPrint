"""Five-seed language exclusion on corrected DebugBench vectors and lexical control."""
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from repairprint.experiments import audit, choose, dense, load, matrix, split
from repairprint.representation import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/lolo_corrected"
OUT.mkdir(parents=True, exist_ok=True)
records, frozen = load("public")
corrected = pq.read_table(ROOT / "data/processed_v2/public/features.parquet").to_pylist()
if [r["sample_id"] for r in records] != [r["sample_id"] for r in corrected]:
    raise AssertionError("corrected feature identities differ")
eligible = [(r, x) for r, x in zip(records, corrected) if r["dataset_id"] == "debugbench"
            and r["benchmark_category"] and r["repair_available"] and r["specification"]]
records, rows = map(list, zip(*eligible))
y = np.asarray([r["benchmark_category"] for r in records])
labels = sorted(set(y))
groups = np.asarray([r["split_group_id"] for r in records])
languages = np.asarray([r["language"] for r in records])
static = matrix(rows, list(FAMILIES), "normalized")
scores = []
predictions = []
for seed in (42, 123, 2026, 3407, 7777):
    train_all, test_all = split(groups, seed)
    for held_language in sorted(set(languages)):
        train = train_all[languages[train_all] != held_language]
        test = test_all[languages[test_all] == held_language]
        if not len(test) or len(set(y[train])) < 2:
            continue
        audit(records, train, test)
        chosen = choose(static[train], .90, 45)
        xtrain, xtest = dense(static[train][:, chosen], static[test][:, chosen])
        lexical = TfidfVectorizer(analyzer=lambda tokens: tokens, min_df=2,
                                  max_features=30000, sublinear_tf=True)
        designs = (("normalized", xtrain, xtest),
                   ("token_tfidf", lexical.fit_transform([rows[i]["tokens"] for i in train]),
                    lexical.transform([rows[i]["tokens"] for i in test])))
        for method, fit_x, test_x in designs:
            guess = LogisticRegression(max_iter=600).fit(fit_x, y[train]).predict(test_x)
            score = f1_score(y[test], guess, labels=labels, average="macro", zero_division=0)
            scores.append(dict(seed=seed, held_language=held_language, method=method,
                               train_rows=len(train), test_rows=len(test), macro_f1=score))
            predictions.extend(dict(seed=seed, held_language=held_language, method=method,
                                    sample_id=records[i]["sample_id"], target=y[i], prediction=pred)
                               for i, pred in zip(test, guess))
            print(seed, held_language, method, score, flush=True)
for name, data in (("per_seed.csv", scores), ("predictions.csv", predictions)):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
