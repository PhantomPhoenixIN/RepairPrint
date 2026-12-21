# Java independent-parser disagreement review

Protocol `java_oracle_protocol_v1.json` was hashed before sample analysis. Results are exploratory on an already inspected CodeNet population. Of 500 hash-selected Java programs excluding the old annotation package, 482 passed both parsers; 18 were excluded with reasons. The independent javac oracle matched 6,838/7,230 coordinate counts. Exact agreement across the 15 tested coordinates occurred for 184/482 programs. Do not describe this as full-registry or span validation.

The raw mismatch counts are 123 branch, 250 assignment, 15 try, and four numeric-literal comparisons. These results and the original protocol are retained unchanged.

Post-result review found distinct scopes worth testing further:

- The oracle counts Java conditional expressions; the frozen shared vocabulary maps `conditional_expression`, while Java's tree-sitter grammar uses `ternary_expression`. The first inspected mismatch has 45 if statements and one ternary, yielding 45 versus 46. No comprehensive per-program causal reconciliation is claimed.
- The oracle explicitly excludes compound assignments. Tree-sitter Java represents simple and compound assignments with `assignment_expression`; the frozen shared mapping counts both. The first reviewed mismatch has 37 such expressions versus 33 simple assignments. This is a definition discrepancy under the frozen contracts, not evidence of universal oracle correctness.
- The oracle includes try-with-resources. The frozen mapping includes `try_statement`, while Java also has `try_with_resources_statement`. A reviewed mismatch has one such construct and observed count zero.
- All four numeric mismatches have one extra recorded count associated with the `float` primitive type. A minimal independent witness, `class T { float f(float x) { return x; } }`, has no numeric literal but v3.1 records two. The shared vocabulary treats Python's `float` literal node as a countable node name, accidentally including Java's unnamed `float` keyword. This is a concrete implementation defect under the numeric-literal definition.

A separately named **v4.0-java-float-type-correction candidate** removes only these Java type-token counts/spans. Three regression checks cover pure type occurrences, mixed numeric literal spans, Python literals, C/C++ and malformed-source invariance. Original v1/v2/v3.1 code and results are untouched. Candidate status remains pending broader independent held-out checks; no post-hoc agreement is promoted to independent validation.

Full caches rebuild in `data/processed_v4/` with resumable per-chunk checksums and explicit changed-coordinate records. The completed public cache is byte-identical to v3.1, so that cohort's features are unchanged. CodeNet/LLMBugFix rebuilding and downstream primary CodeNet propagation were submitted separately. Full secondary-model/transfer propagation remains an open gate.

Execution history: initial Java job 93147 failed to compile the trusted oracle because OpenJDK 8's `tools.jar` was absent from the compiler classpath. No source outcomes were produced by that failed attempt. Added the detected JDK `tools.jar` to compile/run classpaths; job 93149 succeeded. This infrastructure correction did not change the frozen feature definitions. Logs preserve both attempts.
