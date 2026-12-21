"""Trusted constructed counterexamples, separate from benchmark cases."""

from repairprint.representation import extract
from repairprint.sandbox import preflight, test_program

PAIRS = [
    ("literal_value", "def f(x):\n    return x + 1\n", "def f(x):\n    return x + 2\n",
     "assert f(0) == 1"),
    ("operand_role", "def f(x, y):\n    return x - y\n", "def f(x, y):\n    return y - x\n",
     "assert f(2, 1) == 1"),
]


def main():
    preflight()
    for name, original, variant, test in PAIRS:
        a = extract(original, "python")[0]
        b = extract(variant, "python")[0]
        assert a == b, name
        original_result = test_program("python", original, test)
        variant_result = test_program("python", variant, test)
        assert (original_result, variant_result) == ("passed", "test_failure"), name
        print(name, "same_vector", original_result, variant_result)


if __name__ == "__main__":
    main()
