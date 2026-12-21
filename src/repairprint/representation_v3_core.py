"""Version 3 extraction core: traverse expressions embedded in Python f-strings."""
from collections import Counter
from functools import lru_cache
from importlib import import_module

from tree_sitter import Language, Parser

LANGUAGES = ("python", "java", "c", "cpp")
CONSTRUCTS = {
    "organization": {
        "function": "function_definition method_declaration constructor_declaration",
        "branch": "if_statement conditional_expression",
        "loop": "for_statement for_range_loop enhanced_for_statement while_statement do_statement",
        "break": "break_statement", "continue": "continue_statement",
        "switch": "switch_statement match_statement switch_expression",
    },
    "state": {
        "assignment": "assignment assignment_expression named_expression",
        "declaration": "init_declarator variable_declarator",
        "compound_assignment": "augmented_assignment",
        "update_expression": "update_expression",
        "parameter": "formal_parameter parameter_declaration typed_parameter",
    },
    "access": {
        "index": "subscript subscript_expression array_access",
        "attribute": "attribute field_expression field_access",
        "call": "call method_invocation call_expression",
        "arguments": "argument_list",
        "literal_number": "integer float number_literal decimal_integer_literal hex_integer_literal octal_integer_literal binary_integer_literal decimal_floating_point_literal hex_floating_point_literal",
        "literal_null": "none null_literal nullptr null",
    },
    "output": {"return": "return_statement", "yield": "yield yield_statement"},
    "handling": {
        "exception_raise": "raise_statement throw_statement",
        "exception_handler": "except_clause catch_clause",
        "try": "try_statement", "finally": "finally_clause",
        "with": "with_statement", "assert": "assert_statement",
    },
}
NODE_FEATURES = {
    kind: (family, feature)
    for family, features in CONSTRUCTS.items()
    for feature, kinds in features.items()
    for kind in kinds.split()
}
OPERATORS = {
    "+": "add", "-": "subtract", "*": "multiply", "%": "remainder",
    "<": "less", "<=": "less_equal", ">": "greater", ">=": "greater_equal",
    "==": "equal", "!=": "not_equal", "&&": "logical_and", "and": "logical_and",
    "||": "logical_or", "or": "logical_or", "not": "logical_not", "!": "logical_not",
    "&": "bit_and", "|": "bit_or", "^": "bit_xor", "<<": "left_shift", ">>": "right_shift",
    "=": "store", "+=": "add_store", "-=": "subtract_store", "*=": "multiply_store",
    "/=": "divide_store", "++": "increment", "--": "decrement",
}
DIVISIONS = ("python_true_division", "python_floor_division", "java_division", "c_division", "cpp_division")
EXPRESSIONS = frozenset("binary_expression binary_operator boolean_operator comparison_operator unary_expression unary_operator not_operator update_expression assignment assignment_expression augmented_assignment".split())
CONTEXT = {
    ("iteration", "index"): "index_in_loop",
    ("iteration", "assignment"): "assignment_in_loop",
    ("iteration", "compound_assignment"): "compound_in_loop",
    ("iteration", "break"): "break_in_loop",
    ("iteration", "return"): "return_in_loop",
    ("branching", "return"): "return_in_branch",
    ("branching", "index"): "index_in_branch",
}
FAMILIES = {
    **{key: family for family, features in CONSTRUCTS.items() for key in features},
    **{key: "operator" for key in sorted(set(OPERATORS.values()) | set(DIVISIONS))},
    **{key: "context" for key in CONTEXT.values()},
    **{key: "context" for key in ("condition_operators", "iteration_condition_operators", "return_operators", "max_loop_depth", "adjusted_iteration_extent")},
    **{key: "validity" for key in ("parser_error", "recovery_region", "missing_node")},
}
REQUIRES = {
    "declaration": {"java", "c", "cpp"},
    "compound_assignment": {"python"},
    "update_expression": {"java", "c", "cpp"},
    "parameter": {"java", "c", "cpp"},
    "yield": {"python"},
    "exception_raise": {"python", "java", "cpp"},
    "exception_handler": {"python", "java", "cpp"},
    "try": {"python", "java", "cpp"},
    "finally": {"python", "java"},
    "with": {"python"},
    "assert": {"python", "java"},
    "switch": {"python", "java", "c", "cpp"},
    "compound_in_loop": {"python"},
    "increment": {"java", "c", "cpp"},
    "decrement": {"java", "c", "cpp"},
    **{key: {key.split("_")[0]} for key in DIVISIONS},
}
COMMENTS = frozenset(("comment", "line_comment", "block_comment"))

@lru_cache(maxsize=4)
def parser(language):
    if language not in LANGUAGES:
        raise ValueError(language)
    return Parser(Language(import_module(f"tree_sitter_{language}").language()))

def extract(source, language, trace=False):
    data = source.encode()
    root = parser(language).parse(data).root_node
    counts, raw, locations = Counter(), Counter(), {}
    tokens, normalized, identifiers = [], [], {}
    counts["parser_error"] = int(root.has_error)

    def observe(key, node):
        counts[key] += 1
        if trace:
            locations.setdefault(key, []).append([node.start_byte, node.end_byte])

    stack = [(root, 0, False, "", False)]
    while stack:
        node, depth, branch, context, extent = stack.pop()
        kind = node.type
        if kind in COMMENTS:
            continue
        if node.is_error:
            observe("recovery_region", node)
        if node.is_missing:
            observe("missing_node", node)
            continue
        if node.is_named:
            raw[kind] += 1
        key = NODE_FEATURES.get(kind, ("", ""))[1]
        if key:
            observe(key, node)
            if depth and ("iteration", key) in CONTEXT:
                observe(CONTEXT["iteration", key], node)
            if branch and ("branching", key) in CONTEXT:
                observe(CONTEXT["branching", key], node)
        if key == "loop":
            depth += 1
            counts["max_loop_depth"] = max(counts["max_loop_depth"], depth)
        branch = branch or key == "branch"
        if kind in EXPRESSIONS:
            for child in node.children:
                operator = OPERATORS.get(child.type)
                if child.type == "//" and language == "python":
                    operator = "python_floor_division"
                if child.type == "/":
                    operator = "python_true_division" if language == "python" else f"{language}_division"
                if operator:
                    observe(operator, child)
                    if context:
                        observe(context, child)
                    if extent and child.type in ("+", "-"):
                        observe("adjusted_iteration_extent", child)
        if kind == "string" and language == "python":
            token = data[node.start_byte:node.end_byte].decode()
            tokens.append(token)
            normalized.append(token)
            # Tree-sitter places executable expressions inside interpolation nodes.
            # The frozen extractor treated every string as opaque and lost them.
            for child in reversed(node.children):
                if child.type == "interpolation":
                    stack.append((child, depth, branch, context, extent))
            continue
        if not node.children or kind in ("string_literal", "character_literal", "char_literal"):
            token = data[node.start_byte:node.end_byte].decode()
            tokens.append(token)
            normalized.append(f"@{identifiers.setdefault(token, len(identifiers))}" if "identifier" in kind else token)
            continue
        for index in reversed(range(node.child_count)):
            child = node.child(index)
            field = node.field_name_for_child(index)
            child_context = context
            child_extent = extent
            if key == "loop" and field == "condition":
                child_context, child_extent = "iteration_condition_operators", True
            elif key == "loop" and language == "python" and field == "right":
                function = child.child_by_field_name("function")
                child_extent = bool(function and function.text == b"range")
            elif key == "branch" and field == "condition":
                child_context = "condition_operators"
            elif key == "return":
                child_context = "return_operators"
            stack.append((child, depth, branch, child_context, child_extent))
    validity = {"parser_error", "missing_node", "recovery_region"}
    values = {
        key: counts[key] if language in REQUIRES.get(key, LANGUAGES)
        and (key in validity or not root.has_error) else None
        for key in FAMILIES
    }
    return values, tokens, normalized, raw, locations

def retrospective(before, after):
    """Directional changes in independently extracted observation counts."""
    return {key: None if value is None or after[key] is None else after[key] - value
            for key, value in before.items()}
