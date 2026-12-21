import json
from pathlib import Path
import unittest

from repairprint.dedup import near_pairs
from repairprint.representation import extract, retrospective

FIXTURES = (
    ("python", "def f(xs):\n    total = 0\n    for i in range(len(xs)-1):\n        total += xs[i]\n    return total\n"),
    ("java", "class T{ int f(int[] xs){ int total=0; for(int i=0;i<xs.length-1;i++){total+=xs[i];} return total; }}"),
    ("c", "int f(int *xs,int n){int total=0; for(int i=0;i<n-1;i++){total+=xs[i];} return total;}"),
    ("cpp", "int f(int *xs,int n){int total=0; for(int i=0;i<n-1;i++){total+=xs[i];} return total;}"),
)

class ExtractionTest(unittest.TestCase):
    def test_four_language_structural_probes(self):
        for language, code in FIXTURES:
            values, _, alias, _, trace = extract(code, language, trace=True)
            for name in ("loop", "index_in_loop", "return", "add_store", "adjusted_iteration_extent"):
                with self.subTest(language=language, probe=name):
                    self.assertEqual(values[name], 1)
                    self.assertTrue(trace[name])
            self.assertEqual(values["parser_error"], 0)
            renamed = code.replace("total", "result").replace("xs", "values")
            after, _, after_alias, _, _ = extract(renamed, language)
            self.assertEqual(values, after)
            self.assertEqual(alias, after_alias)
            unadjusted, *_ = extract(code.replace("-1", ""), language)
            self.assertEqual(retrospective(values, unadjusted)["adjusted_iteration_extent"], -1)

    def test_parse_failure_preserves_only_validity(self):
        values, *_ = extract("def foo(\n", "python")
        self.assertEqual(values["parser_error"], 1)
        self.assertIsNone(values["return"])

    def test_near_duplicate_prefix_filter(self):
        base = {(i,) for i in range(100)}
        similar = {(i,) for i in range(97)} | {(i,) for i in range(130, 133)}
        self.assertEqual(list(near_pairs([base, similar, {(1000,)}])), [(0, 1)])

if __name__ == "__main__":
    unittest.main()
