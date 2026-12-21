# Interim critical self-review (9 December 2026), not external peer review

These are critical self-review passes over the current draft. They are not
independent external reviews. Final review must be repeated after the
versioned extractor correction, dependent reruns, and manuscript rewrite.

## Program analysis and representation reviewer

- **Scientific weakness, Section RQ1:** Validation remains incomplete across
  241 supported feature-language pairs. **Response:** 227 pairs now have an
  independent positive fixture; 79 of 81 non-operator construct fixtures pass.
  C++ `nullptr` and Python `yield` double counts are confirmed in frozen v1.
  A separate v2 extractor and reanalysis jobs are staged. **Open:** corrected
  downstream results, negative/nested/boundary checks, and independent human
  annotation of the 400 prepared forms.
- **Scientific weakness, formulation/RQ8:** Exact-vector equality needs an
  explicit limit. **Response:** proved deterministic indistinguishability,
  derived sample oracle accuracy/error, and added constructed and real source
  examples. **Open:** complete controlled mutation and semantic enrichment.

## Empirical SE and statistical methodology reviewer

- **Construct weakness, RQ4:** LLMBugFix status was treated too similarly to
  CodeNet outcomes. **Response:** audited the one-case local judge and fully
  reconciled the 141,216-to-109,930 lineage; revised wording. **Open:** no
  demonstrated parity with official CodeNet judging.
- **Statistical weakness, RQ2/RQ7:** Single-holdout intervals and 45-feature
  choice need stronger sensitivity. **Response:** completed five-seed controls,
  a 10-to-70 feature-budget sweep, nested learning curves, and paired
  Java/C++ task bootstrap. **Open:** corrected-vector reruns, nested tuning,
  model-fitting variation, and multiplicity plan. A validation-chosen
  abstention threshold and five grouped corrected-vector CodeNet learner
  comparisons have completed; external shift validation remains open.

## Automated repair and ML reviewer

- **Scientific weakness, RQ7:** Java/C++ absence invalidated multilingual
  implication. **Response:** repaired sandbox configuration, verified canonical
  and buggy programs, and executed 9,420 new candidate evaluations.
- **Scientific weakness, RQ7/qualitative:** Why retrieval harms repair remains
  unidentified. **Response:** preserved negative outcomes in three languages,
  completed a length-matched seven-arm Python content ablation, ran a
  different-family DeepSeek generator, and inspected sampled help/harm cases.
  GPU-precision replay then matched all 642 frozen selections and verified
  grades for five changed corrected selections. **Open:** same-mechanism oracle
  examples, broader model/language replication, and independent behavioral tests.
