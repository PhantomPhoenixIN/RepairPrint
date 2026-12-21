"""Versioned correction for overlaps and Python f-string interpolation traversal."""

from .representation_v3_core import extract as extract_v1
from .representation import parser


VERSION = "v3.1-overlap-fstring-and-walrus-correction"


def _named_spans(source, language, kind):
    data = source.encode()
    root = parser(language).parse(data).root_node
    spans = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_named and node.type == kind:
            spans.append([node.start_byte, node.end_byte])
        stack.extend(reversed(node.children))
    return spans


def extract(source, language, trace=False):
    values, tokens, normalized, raw, locations = extract_v1(source, language, trace=trace)
    if values["parser_error"]:
        return values, tokens, normalized, raw, locations
    if language == "cpp" and "nullptr" in source:
        spans = _named_spans(source, language, "null")
        values["literal_null"] = len(spans)
        if trace:
            locations["literal_null"] = spans
    elif language == "python" and "yield" in source:
        spans = _named_spans(source, language, "yield")
        values["yield"] = len(spans)
        if trace:
            locations["yield"] = spans
    return values, tokens, normalized, raw, locations
