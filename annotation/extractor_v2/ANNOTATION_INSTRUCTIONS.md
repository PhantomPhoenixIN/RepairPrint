# Independent extractor annotation package

This package contains 400 actual programs selected with seed 20261208 from
DebugBench and CodeNet. The sources are read-only archival samples. Labels in
`sample_manifest.csv` are native benchmark or execution metadata and must not
be interpreted as independent defect mechanisms.

Annotators should work independently and record a count and exact UTF-8 byte
start/end spans for every supported coordinate in
`blank_annotation_form.csv`. Use `uncertain=1` with a note when a construct is
ambiguous; do not silently guess. Unsupported coordinates are omitted from the
form. Count only source syntax, not apparent constructs inside comments or
ordinary string literals. Parser-invalid source requires a separate recovery
note; do not infer constructs that the defined extractor deliberately masks.

Before annotation, reviewers need the exact coordinate definitions in
`configs/ontology/v1.json` and the current language mapping in
`src/repairprint/representation.py`. The program source path and SHA-256 are in
the manifest. Annotators should not inspect the extractor's predicted counts
or coordinate traces until their first pass is submitted.

Adjudication requires a separate reviewer to compare submitted forms, flag
disagreements, document decisions and retain both original forms. Count and
span agreement must be computed only from genuinely independent submissions.
No human annotations, agreement estimates, or adjudications are present yet.
