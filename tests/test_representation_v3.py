"""Regression checks for the versioned Python interpolation correction."""

from repairprint.representation_v2 import extract as extract_v2
from repairprint.representation_v3 import extract as extract_v3


def test_fstring_embedded_expressions_are_counted_with_spans():
    source = 'print(f"{a.b} {f(x)} {x[0]} {x+1}")'
    old = extract_v2(source, "python", trace=True)
    values, _, _, _, spans = extract_v3(source, "python", trace=True)
    assert old[0]["attribute"] == 0
    assert values["attribute"] == 1
    assert values["call"] == 2
    assert values["index"] == 1
    assert values["add"] == 1
    assert [source.encode()[a:b] for a, b in spans["attribute"]] == [b"a.b"]
    assert [source.encode()[a:b] for a, b in spans["index"]] == [b"x[0]"]


def test_literal_fstring_text_and_other_languages_do_not_add_counts():
    cases = (
        ("python", 'print(f"literal a.b and f(x) only")'),
        ("java", 'class T { String f() { return "a.b f(x)"; } }'),
        ("c", 'char *f() { return "a.b f(x)"; }'),
        ("cpp", 'const char *f() { return "a.b f(x)"; }'),
    )
    for language, source in cases:
        assert extract_v2(source, language)[0] == extract_v3(source, language)[0]


def test_v2_overlap_corrections_are_retained():
    for language, source, key in (
        ("cpp", "void *f() { return nullptr; }", "literal_null"),
        ("python", "def f(x):\n    yield x\n", "yield"),
    ):
        assert extract_v3(source, language)[0][key] == 1


def test_walrus_assignment_is_counted():
    source = 'print((result := solve(1)))'
    assert extract_v2(source, "python")[0]["assignment"] == 0
    assert extract_v3(source, "python")[0]["assignment"] == 1
