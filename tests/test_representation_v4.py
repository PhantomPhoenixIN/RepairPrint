"""Regression witnesses from independent javac validation; no corpus labels."""
from repairprint.representation_v3 import extract as old_extract
from repairprint.representation_v4 import extract


def test_java_float_type_is_not_a_numeric_literal():
    source = "class T { float f(float x) { return x; } }"
    assert old_extract(source, "java")[0]["literal_number"] == 2
    values, _, _, _, spans = extract(source, "java", trace=True)
    assert values["parser_error"] == 0
    assert values["literal_number"] == 0
    assert not spans.get("literal_number")


def test_java_numeric_literal_spans_exclude_float_type_keywords():
    source = 'class T { float x = 1.5f; double y = 2; String s = "float 99"; }'
    values, _, _, _, spans = extract(source, "java", trace=True)
    assert values["literal_number"] == 2
    assert [source.encode()[start:end] for start, end in spans["literal_number"]] == [b"1.5f", b"2"]


def test_python_float_literal_and_other_languages_are_unchanged():
    for language, source in (
        ("python", "x = 1.5\n"),
        ("c", "float f(float x) { return x + 1.5f; }"),
        ("cpp", "float f(float x) { return x + 1.5f; }"),
        ("java", 'class T { String x = "float"; int f(){return 1;} }'),
        ("java", "class T { float f("),
    ):
        assert extract(source, language, trace=True) == old_extract(source, language, trace=True)
