"""Small execution-verified source mutation and invariance corpus (v2 exploratory)."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from repairprint.representation import FAMILIES, extract
from repairprint.sandbox import isolated, preflight, test_program

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/verified_mutations"
SRC = ROOT / "qualitative_case_programs/verified_mutations"
OUT.mkdir(parents=True, exist_ok=True)
SRC.mkdir(parents=True, exist_ok=True)

CASES = {
    "boundary": ("if x <= 0:\n        return 1\n    return 0", "if x < 0:\n        return 1\n    return 0",
                 "if (x <= 0) return 1; return 0;", "if (x < 0) return 1; return 0;", "f(0) == 1"),
    "literal": ("return x + 1", "return x + 2", "return x + 1;", "return x + 2;", "f(2) == 3"),
    "operand_order": ("return x - y", "return y - x", "return x - y;", "return y - x;", "f(2,1) == 1"),
}


def materialize(language, mechanism, body, check, rename=False, comment=False):
    parameter = "x, y" if mechanism == "operand_order" else "x"
    if language == "python":
        source = f"def f({parameter}):\n    {body}\n"
        tests = f"assert {check}\n"
        if rename:
            source = source.replace("x", "value").replace("y", "other")
            tests = tests.replace("f(", "f(")
        if comment:
            source = "# if while return x + 999\n" + source
        return source, tests
    params = "int x, int y" if mechanism == "operand_order" else "int x"
    if rename:
        params = params.replace("x", "value").replace("y", "other")
        body = body.replace("x", "value").replace("y", "other")
    if language == "java":
        source = f"class Main {{ static int f({params}) {{ {body} }} public static void main(String[] args) {{ if (!({check})) throw new AssertionError(); }} }}"
        if comment:
            source = "// if while return x + 999\n" + source
        return source, ""
    source = f"int f({params}) {{ {body} }}"
    if comment:
        source = "// if while return x + 999\n" + source
    header = "assert.h" if language == "c" else "cassert"
    return source, f"#include <{header}>\nint main() {{ assert({check}); }}\n"


def execute(language, source, tests):
    if language != "c":
        return test_program(language, source, tests)
    with TemporaryDirectory(prefix="repairprint_c_mutation_") as temporary:
        work = Path(temporary)
        (work / "main.c").write_text(source + "\n" + tests)
        code, _ = isolated(work, ["/usr/bin/gcc", "-std=c11", "-O0", "main.c", "-o", "main"],
                           25, 1024**3)
        if code != 0:
            return "compile_failure" if code != "timeout" else "compile_timeout"
        code, _ = isolated(work, ["/work/main"], 5, 512 * 1024**2)
        return "passed" if code == 0 else ("timeout" if code == "timeout" else "test_failure")


def distance(left, right):
    active = [key for key in FAMILIES if left[key] is not None and right[key] is not None]
    return sum(abs(left[key] - right[key]) for key in active) / max(1, len(active))


def main():
    preflight()
    results = []
    for language in ("python", "java", "c", "cpp"):
        for mechanism, (py_good, py_bad, compiled_good, compiled_bad, check) in CASES.items():
            good_body = py_good if language == "python" else compiled_good
            bad_body = py_bad if language == "python" else compiled_bad
            source, tests = materialize(language, mechanism, good_body, check)
            mutant, mutant_tests = materialize(language, mechanism, bad_body, check)
            renamed, renamed_tests = materialize(language, mechanism, good_body, check, rename=True)
            commented, commented_tests = materialize(language, mechanism, good_body, check, comment=True)
            variants = (("original", source, tests), ("defect_mutant", mutant, mutant_tests),
                        ("identifier_rename", renamed, renamed_tests), ("comment_insertion", commented, commented_tests))
            vectors = {}
            for variant, code, test in variants:
                path = SRC / f"{language}_{mechanism}_{variant}.txt"
                path.write_text(code + "\n/* TEST HARNESS */\n" + test)
                result = execute(language, code, test)
                vector = extract(code, language)[0]
                vectors[variant] = vector
                results.append(dict(language=language, mechanism=mechanism, variant=variant,
                                    outcome=result, source_path=str(path.relative_to(ROOT)),
                                    source_sha256=hashlib.sha256(code.encode()).hexdigest(),
                                    exact_vector_equal_to_original=vector == vectors["original"],
                                    normalized_l1_distance=distance(vector, vectors["original"]),
                                    changed_coordinates=";".join(key for key in FAMILIES
                                                                 if vector[key] != vectors["original"][key])))
            assert [r["outcome"] for r in results[-4:]] == ["passed", "test_failure", "passed", "passed"], (language, mechanism, results[-4:])
            assert vectors["identifier_rename"] == vectors["original"]
            assert vectors["comment_insertion"] == vectors["original"]
    with (OUT / "per_variant.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = {"languages": 4, "mechanisms": 3, "originals": 12, "verified_failing_mutants": 12,
               "verified_passing_preserving_variants": 24,
               "mutant_exact_collisions": sum(r["exact_vector_equal_to_original"] for r in results
                                              if r["variant"] == "defect_mutant")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
