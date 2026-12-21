"""Independent Python AST comparisons and comment-invariance on frozen real sources."""
import ast
import csv
import hashlib
import json
from pathlib import Path

from repairprint.representation import FAMILIES
from repairprint.representation_v2 import extract

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "annotation/extractor_v2/sample_manifest.csv"
OUT = ROOT / "results/revision_v2/automated_extractor_audit"
OUT.mkdir(parents=True, exist_ok=True)

AST_KINDS = {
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

rows = list(csv.DictReader(MANIFEST.open(newline="")))
comparisons = []
invariance = []
for item in rows:
    source = (ROOT / item["source_path"]).read_text()
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != item["source_sha256"]:
        raise AssertionError("source digest mismatch: " + item["sample_id"])
    original = extract(source, item["language"], trace=True)[0]
    suffix = "# if yield nullptr return 7\n" if item["language"] == "python" else "// if yield nullptr return 7\n"
    changed = extract(source + "\n" + suffix, item["language"], trace=True)[0]
    differences = sorted(key for key in FAMILIES if original[key] != changed[key])
    invariance.append(dict(sample_id=item["sample_id"], language=item["language"],
                           source_sha256=digest, parser_error=original["parser_error"],
                           changed_coordinates=";".join(differences), passed=int(not differences)))
    if item["language"] != "python":
        continue
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        continue
    if original["parser_error"]:
        continue
    nodes = list(ast.walk(tree))
    for coordinate, types in AST_KINDS.items():
        expected = sum(isinstance(node, types) for node in nodes)
        actual = original[coordinate]
        comparisons.append(dict(sample_id=item["sample_id"], coordinate=coordinate,
                                expected_ast=expected, observed_v2=actual,
                                match=int(expected == actual), source_sha256=digest))

for name, data in (("comment_invariance.csv", invariance), ("python_ast_comparison.csv", comparisons)):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
summary = dict(sampled_programs=len(rows), comment_invariance_passed=sum(r["passed"] for r in invariance),
               python_ast_programs=len({r["sample_id"] for r in comparisons}),
               python_ast_coordinate_checks=len(comparisons),
               python_ast_matches=sum(r["match"] for r in comparisons),
               scope="Automated structural checks; no human agreement or mechanism validation")
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2), flush=True)
