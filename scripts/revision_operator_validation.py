"""Independent literal operator fixtures: exact counts, spans, negative controls."""

import csv
from pathlib import Path

from repairprint.representation import FAMILIES, LANGUAGES, REQUIRES, extract

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_v2/extractor/operator_validation.csv"
GLYPHS = {
    "add": "+", "subtract": "-", "multiply": "*", "remainder": "%",
    "less": "<", "less_equal": "<=", "greater": ">", "greater_equal": ">=",
    "equal": "==", "not_equal": "!=", "logical_and": "&&", "logical_or": "||",
    "logical_not": "!", "bit_and": "&", "bit_or": "|", "bit_xor": "^",
    "left_shift": "<<", "right_shift": ">>", "store": "=", "add_store": "+=",
    "subtract_store": "-=", "multiply_store": "*=", "divide_store": "/=",
    "increment": "++", "decrement": "--", "python_true_division": "/",
    "python_floor_division": "//", "java_division": "/", "c_division": "/", "cpp_division": "/",
}


def source_for(language, key, glyph, count):
    if language == "python":
        symbol = {"logical_and": "and", "logical_or": "or", "logical_not": "not"}.get(key, glyph)
    else:
        symbol = glyph
    if key in ("store", "add_store", "subtract_store", "multiply_store", "divide_store"):
        operation = f"x {symbol} y"
        body = [operation] * count + ["return x"]
    elif key in ("increment", "decrement"):
        body = [f"x{symbol}"] * count + ["return x"]
    elif key == "logical_not":
        body = [f"{symbol} x"] * count
        body[-1] = "return " + body[-1]
    else:
        body = [f"x {symbol} y"] * count
        body[-1] = "return " + body[-1]
        if count == 2:
            # Parentheses force a C/C++ expression rather than a declaration-like parse.
            body[0] = "(" + body[0] + ")"
    if language == "python":
        return "def f(x, y):\n" + "".join("    " + line + "\n" for line in body), symbol
    return "int f(int x, int y) { " + " ".join(line + ";" for line in body) + " }", symbol


def check(language, key, count):
    source, symbol = source_for(language, key, GLYPHS[key], count)
    values, _, _, _, spans = extract(source, language, trace=True)
    actual = values[key]
    observed_spans = spans.get(key, [])
    snippets = [source.encode()[start:end].decode() for start, end in observed_spans]
    success = actual == count and len(observed_spans) == count and all(x == symbol for x in snippets)
    return dict(language=language, coordinate=key, expected=count, actual=actual,
                source=source.replace("\n", "\\n"), expected_span_text=symbol,
                observed_span_text=";".join(snippets), observed_span_count=len(observed_spans),
                passed=int(success))


def main():
    rows = []
    for key in GLYPHS:
        assert FAMILIES[key] == "operator"
        for language in LANGUAGES:
            if language not in REQUIRES.get(key, LANGUAGES):
                continue
            for count in (1, 2):
                rows.append(check(language, key, count))
            # The negative fixture has no target operator.
            negative = "def f(x, y):\n    return x\n" if language == "python" else "int f(int x, int y) { return x; }"
            values, _, _, _, spans = extract(negative, language, trace=True)
            rows.append(dict(language=language, coordinate=key, expected=0, actual=values[key],
                             source=negative.replace("\n", "\\n"), expected_span_text="",
                             observed_span_text=";".join(negative.encode()[a:b].decode() for a,b in spans.get(key, [])),
                             observed_span_count=len(spans.get(key, [])),
                             passed=int(values[key] == 0 and not spans.get(key))))
    with OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    failures = [r for r in rows if not r["passed"]]
    print({"fixtures": len(rows), "operator_language_pairs": len(rows)//3, "failures": len(failures)})
    for row in failures[:15]:
        print("FAIL", row["language"], row["coordinate"], row["expected"], row["actual"], row["observed_span_text"])


if __name__ == "__main__":
    main()
