# Extractor discrepancies and versioned correction

## C++ `nullptr` double count (2026-12-09)

The frozen v1 extractor maps both a Tree-sitter `null` node and its overlapping
`nullptr` child to `literal_null`. For this minimal valid C++ source:

```cpp
void *f() { return nullptr; }
```

the independent count expectation is one null literal. The v1 extractor
returns `literal_null=2` with two identical byte spans `[19,26]`, and
`parser_error=0`. Python `None`, Java `null`, and C `NULL` each count once in
minimal fixtures. The discrepancy is an instrument error, not a claim about
defect behavior.

## Python `yield` double count (2026-12-09)

The same overlap occurs for a valid Python generator:

```python
def f(x):
    yield x
```

The independent expectation is one yield construct; v1 reports `yield=2`
from the enclosing named `yield` node and its child keyword token. A
minimal positive-fixture suite records 79 passing construct-language cases
and these two failures in
`results/revision_v2/extractor/construct_validation.csv`.

The v1 extractor and all frozen v1 artifacts remain unchanged. Job
`92589.hn01` counted affected rows; jobs `92590.hn01` and `92591.hn01`
rebuilt all 4,744 public and 251,529 CodeNet vectors with strict identity
and unaffected-field checks. Corrected grouped classification, exact-vector
collisions, native retrieval, and changed-example repair were recomputed.
The machine-readable comparison is
`results/revision_v2/extractor/downstream_impact.json`. Comparisons must
name the extractor version.

`src/repairprint/representation_v2.py` is the narrow versioned correction.
Its focused regression checks pass for both defects, repeated occurrences,
string confusables, and unaffected minimal
sources. All 81 construct fixtures and 24 parser-validity fixtures pass under
v2; the v2 support manifest shows one passing positive fixture for all 241
supported pairs. This does not establish comprehensive nested or boundary
behavior. A full original-GPU-precision replay of hybrid repair example
selection is queued as job `92634.hn01` after one CPU near-tie mismatch.
No frozen result is replaced.
