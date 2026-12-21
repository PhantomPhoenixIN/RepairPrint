"""Regression checks for versioned overlap corrections."""

from repairprint.representation import extract as frozen_extract
from repairprint.representation_v2 import extract as corrected_extract


def test_cpp_nullptr_is_one_literal():
    source = "void *f() { return nullptr; }"
    old = frozen_extract(source, "cpp", trace=True)
    new = corrected_extract(source, "cpp", trace=True)
    assert old[0]["literal_null"] == 2
    assert new[0]["literal_null"] == 1
    assert new[4]["literal_null"] == [[19, 26]]
    assert {key for key in old[0] if old[0][key] != new[0][key]} == {"literal_null"}


def test_python_yield_is_one_construct():
    source = "def f(x):\n    yield x\n"
    old = frozen_extract(source, "python", trace=True)
    new = corrected_extract(source, "python", trace=True)
    assert old[0]["yield"] == 2
    assert new[0]["yield"] == 1
    assert new[4]["yield"] == [[14, 21]]
    assert {key for key in old[0] if old[0][key] != new[0][key]} == {"yield"}


def test_unaffected_sources_stay_identical():
    cases = (("python", "def f():\n    return None\n"),
             ("java", "class T { Object f() { return null; } }"),
             ("c", "void *f() { return NULL; }"),
             ("cpp", "void *f() { return NULL; }"))
    for language, source in cases:
        assert frozen_extract(source, language, trace=True) == corrected_extract(source, language, trace=True)


def test_multiple_cpp_nullptr_and_string_confusable():
    source = 'void *f(bool x) { const char *s = "nullptr"; return x ? nullptr : nullptr; }'
    values, _, _, _, spans = corrected_extract(source, "cpp", trace=True)
    assert values["parser_error"] == 0
    assert values["literal_null"] == 2
    assert [source.encode()[a:b] for a, b in spans["literal_null"]] == [b"nullptr", b"nullptr"]


def test_multiple_python_yields_and_string_confusable():
    source = 'def f():\n    text = "yield"\n    yield 1\n    yield from [2]\n'
    values, _, _, _, spans = corrected_extract(source, "python", trace=True)
    assert values["parser_error"] == 0
    assert values["yield"] == 2
    assert [source.encode()[a:b] for a, b in spans["yield"]] == [b"yield 1", b"yield from [2]"]
