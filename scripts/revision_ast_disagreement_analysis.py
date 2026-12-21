"""Explain cross-parser count differences using explicit AST definition adjustments."""
import ast
import csv
import json
import io
import tokenize
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/automated_extractor_audit"
source_by_id = {r["sample_id"]: r for r in csv.DictReader(
    (ROOT / "annotation/extractor_v2/sample_manifest.csv").open(newline=""))}
comparisons = list(csv.DictReader((OUT / "python_ast_comparison.csv").open(newline="")))
rows = []
for item in comparisons:
    if item["match"] != "0":
        continue
    source = (ROOT / source_by_id[item["sample_id"]]["source_path"]).read_text()
    nodes = list(ast.walk(ast.parse(source)))
    coordinate = item["coordinate"]
    expected = int(item["expected_ast"])
    observed = int(item["observed_v2"])
    if coordinate == "index":
        annotations = []
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                annotations.extend(arg.annotation for arg in
                                   node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                                   if arg.annotation is not None)
                if node.returns is not None:
                    annotations.append(node.returns)
            elif isinstance(node, ast.AnnAssign):
                annotations.append(node.annotation)
        adjustment = sum(isinstance(n, ast.Subscript) for annotation in annotations
                         for n in ast.walk(annotation))
        adjusted = expected - adjustment
        reason = "type_annotation_subscript"
    elif coordinate == "branch":
        adjustment = sum(token.type == tokenize.NAME and token.string == "elif"
                         for token in tokenize.generate_tokens(io.StringIO(source).readline))
        adjusted = expected - adjustment
        reason = "elif_keyword"
    elif coordinate == "assignment":
        adjustment = sum(len(node.targets) - 1 for node in nodes if isinstance(node, ast.Assign))
        adjusted = expected + adjustment
        reason = "chained_assignment"
    else:
        adjustment, adjusted, reason = 0, expected, "unclassified"
    rows.append(dict(sample_id=item["sample_id"], coordinate=coordinate,
                     ast_count=expected, extractor_count=observed,
                     definition_adjustment=adjustment, adjusted_ast_count=adjusted,
                     proposed_reason=reason, explained=int(adjusted == observed)))
with (OUT / "disagreement_analysis.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
summary = dict(raw_disagreements=len(rows), adjusted_matches=sum(row["explained"] for row in rows),
               unresolved=len(rows)-sum(row["explained"] for row in rows),
               by_coordinate={key: dict(disagreements=sum(row["coordinate"] == key for row in rows),
                                        adjusted_matches=sum(row["coordinate"] == key and row["explained"] for row in rows))
                              for key in sorted({row["coordinate"] for row in rows})},
               scope="Post-hoc definition reconciliation; adjusted matches are not independent validation")
(OUT / "disagreement_analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
