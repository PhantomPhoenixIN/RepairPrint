"""Independent v2 boundary checks; these do not exhaust 70-coordinate validity."""

from repairprint.representation import FAMILIES, LANGUAGES, REQUIRES, extract


SOURCES = {
    "python": "def f(a):\n    x = 1\n    for i in range(2):\n        if i < a:\n            x += i\n    return x\n",
    "java": "class A { int f(int a) { int x=1; for (int i=0; i<2; i++) { if(i<a) { x+=i; } } return x; } }",
    "c": "int f(int a) { int x=1; for (int i=0; i<2; i++) { if(i<a) { x+=i; } } return x; }",
    "cpp": "int f(int a) { int x=1; for (int i=0; i<2; i++) { if(i<a) { x+=i; } } return x; }",
}


def test_basic_exact_counts_and_spans():
    for language, source in SOURCES.items():
        values, _, _, _, spans = extract(source, language, trace=True)
        for key in ("function", "branch", "loop", "assignment", "return", "max_loop_depth"):
            assert values[key] == 1, (language, key, values[key])
        assert values["parser_error"] == 0
        for key in ("function", "branch", "loop", "return"):
            assert len(spans[key]) == 1
            start, end = spans[key][0]
            snippet = source.encode()[start:end]
            assert snippet and 0 <= start < end <= len(source.encode())


def test_comments_are_invariant_for_all_coordinates():
    distraction = "\n/* if (x<0) return a[3] + 9; while(x) throw 1; */\n"
    for language, source in SOURCES.items():
        comment = "\n# if x < 0: return a[3] + 9\n" if language == "python" else distraction
        original = extract(source, language)[0]
        changed = extract(comment + source, language)[0]
        assert original == changed, language


def test_unsupported_coordinates_are_na():
    for language, source in SOURCES.items():
        values = extract(source, language)[0]
        for key in FAMILIES:
            if language not in REQUIRES.get(key, LANGUAGES):
                assert values[key] is None, (language, key)


def test_strings_do_not_supply_ordinary_constructs():
    strings = {
        "python": 's = "if while return [3] + 9"\n',
        "java": 'class A { String s = "if while return [3] + 9"; }',
        "c": 'char *s = "if while return [3] + 9";',
        "cpp": 'const char *s = "if while return [3] + 9";',
    }
    for language, source in strings.items():
        values = extract(source, language)[0]
        assert values["parser_error"] == 0
        for key in ("branch", "loop", "return", "index", "add"):
            assert values[key] == 0, (language, key, values[key])
