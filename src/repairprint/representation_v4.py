"""Candidate v4: exclude Java primitive float type tokens from numeric literals.

The shared v1 vocabulary contains Python's named `float` literal node. Java
also uses an unnamed `float` type keyword, which must not become a literal.
All original versions remain importable and unchanged.
"""
from .representation_v3 import extract as extract_previous
from .representation import parser

VERSION = "v4.0-java-float-type-correction"


def extract(source, language, trace=False):
    values, tokens, normalized, raw, locations = extract_previous(source, language, trace=trace)
    if language != "java" or values["parser_error"] or "float" not in source:
        return values, tokens, normalized, raw, locations
    data = source.encode()
    stack = [parser(language).parse(data).root_node]
    type_spans = set()
    while stack:
        node = stack.pop()
        if node.type == "float" and not node.is_named:
            type_spans.add((node.start_byte, node.end_byte))
        stack.extend(node.children)
    values["literal_number"] -= len(type_spans)
    if trace and "literal_number" in locations:
        locations["literal_number"] = [span for span in locations["literal_number"] if tuple(span) not in type_spans]
    return values, tokens, normalized, raw, locations
