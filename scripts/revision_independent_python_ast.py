"""Apply predeclared AST count definitions to an unseen CodeNet Python sample."""

import ast
import argparse
import csv
import hashlib
import heapq
import io
import json
import tokenize
from pathlib import Path

import pyarrow.parquet as pq

from repairprint.representation_v3 import VERSION, extract


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/revision_v3"
EXCLUDED = {r["sample_id"] for r in csv.DictReader(
    (ROOT / "annotation/extractor_v2/sample_manifest.csv").open(newline=""))}
K = 500
KINDS = {
    "function": (ast.FunctionDef, ast.AsyncFunctionDef),
    "branch": (ast.If, ast.IfExp),
    "loop": (ast.For, ast.AsyncFor, ast.While),
    "break": (ast.Break,),
    "continue": (ast.Continue,),
    "assignment": (ast.Assign, ast.AnnAssign, ast.NamedExpr),
    "compound_assignment": (ast.AugAssign,),
    "index": (ast.Subscript,),
    "attribute": (ast.Attribute,),
    "call": (ast.Call,),
    "return": (ast.Return,),
    "yield": (ast.Yield, ast.YieldFrom),
    "exception_raise": (ast.Raise,),
    "try": (ast.Try,),
    "with": (ast.With, ast.AsyncWith),
    "assert": (ast.Assert,),
}


def adjusted_counts(source, nodes):
    counts = {name: sum(isinstance(node, types) for node in nodes)
              for name, types in KINDS.items()}
    counts["branch"] -= sum(token.type == tokenize.NAME and token.string == "elif"
                            for token in tokenize.generate_tokens(io.StringIO(source).readline))
    counts["assignment"] += sum(len(node.targets) - 1 for node in nodes
                                 if isinstance(node, ast.Assign))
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
    # Tree-sitter represents bare List[int] annotations as generic_type, while
    # qualified typing.List[int] annotations remain subscript nodes.
    counts["index"] -= sum(isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                            for annotation in annotations
                            for node in ast.walk(annotation))
    return counts


def sample(salt, excluded):
    # Lowest SHA-256 ranks choose an order-independent sample before parsing or extraction.
    heap = []
    eligible = 0
    path = ROOT / "data/processed/codenet/records.parquet"
    for batch in pq.ParquetFile(path).iter_batches(columns=["sample_id", "dataset_id", "language", "buggy_code"], batch_size=4096):
        for row in batch.to_pylist():
            if row["dataset_id"] != "codenet" or row["language"] != "python" or not row["buggy_code"] or row["sample_id"] in excluded:
                continue
            eligible += 1
            rank = int.from_bytes(hashlib.sha256((salt + ":" + row["sample_id"]).encode()).digest(), "big")
            item = (-rank, row["sample_id"], row["buggy_code"])
            if len(heap) < K:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    return eligible, sorted(heap, reverse=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--confirmatory", action="store_true")
    cli.add_argument("--final-holdout", action="store_true")
    cli.add_argument("--post-fix-holdout", action="store_true")
    args = cli.parse_args()
    if sum((args.confirmatory, args.final_holdout, args.post_fix_holdout)) > 1:
        cli.error("choose one holdout")
    out_name = ("independent_python_ast_post_fix_holdout" if args.post_fix_holdout else
                "independent_python_ast_final_holdout" if args.final_holdout else
                "independent_python_ast_confirmation" if args.confirmatory else "independent_python_ast")
    out = BASE / out_name
    out.mkdir(parents=True, exist_ok=True)
    excluded = set(EXCLUDED)
    salt = ("independent-ast-post-fix-v1" if args.post_fix_holdout else
            "independent-ast-final-v1" if args.final_holdout else
            "independent-ast-confirm-v1" if args.confirmatory else "independent-ast-v1")
    if args.confirmatory or args.final_holdout or args.post_fix_holdout:
        previous_names = ["independent_python_ast"]
        if args.final_holdout or args.post_fix_holdout:
            previous_names.append("independent_python_ast_confirmation")
        if args.post_fix_holdout:
            previous_names.append("independent_python_ast_final_holdout")
        for previous_name in previous_names:
            previous = BASE / previous_name
            for name in ("comparisons.csv", "skipped.csv"):
                with (previous / name).open(newline="") as handle:
                    excluded.update(row["sample_id"] for row in csv.DictReader(handle))
    eligible, selected = sample(salt, excluded)
    results = []
    skipped = []
    for _, sample_id, source in selected:
        digest = hashlib.sha256(source.encode()).hexdigest()
        try:
            nodes = list(ast.walk(ast.parse(source)))
        except (SyntaxError, ValueError, tokenize.TokenError) as exc:
            skipped.append(dict(sample_id=sample_id, source_sha256=digest, reason="python_ast_parse_error"))
            continue
        observed = extract(source, "python")[0]
        if observed["parser_error"]:
            skipped.append(dict(sample_id=sample_id, source_sha256=digest, reason="tree_sitter_parse_error"))
            continue
        try:
            expected = adjusted_counts(source, nodes)
        except (SyntaxError, ValueError, tokenize.TokenError):
            skipped.append(dict(sample_id=sample_id, source_sha256=digest, reason="python_tokenize_error"))
            continue
        for coordinate, count in expected.items():
            actual = observed[coordinate]
            results.append(dict(sample_id=sample_id, source_sha256=digest,
                                coordinate=coordinate, expected=count, observed=actual,
                                match=int(count == actual)))
    with (out / "comparisons.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (out / "skipped.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "source_sha256", "reason"])
        writer.writeheader()
        writer.writerows(skipped)
    summary = dict(extractor_version=VERSION, eligible_python_records=eligible, selected=len(selected),
                   evaluated_programs=len({r["sample_id"] for r in results}),
                   skipped=len(skipped), comparisons=len(results),
                   matches=sum(r["match"] for r in results),
                   mismatches_by_coordinate={name: sum(r["coordinate"] == name and not r["match"] for r in results)
                                             for name in KINDS},
                   selection=f"lowest SHA-256 ranks of {salt}:sample_id, excluding prior audit and development samples",
                   definitions="Fixed before inspecting this sample; Python AST with explicit elif, chained assignment, and annotation-only subscript adjustments")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
