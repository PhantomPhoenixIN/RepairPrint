# Qualitative analysis, revision v2 (in progress)

The 180-case identifier sample was frozen by
`scripts/revision_qualitative_sample.py` before source inspection. The
interpretations below use actual archived records; the two executable
counterexamples in `qualitative_case_programs/constructed_collision_witnesses.py`
are separately marked as constructed. This is researcher analysis, not
independent human annotation.

## Real collision 1: a string boundary hidden from source counts

CodeNet submissions `codenet/s257623894` (native status `timeout`) and
`codenet/s068934410` (`runtime_failure`) are Python submissions for the same
task, `codenet:p03894`. Their original 70-coordinate vectors are identical;
both parse without a Tree-sitter error and expose 62 non-NA coordinates. The
only source difference is a semicolon **inside a string literal**:

```diff
- exec("a,b=d=j();u+=u in d and a+b-2*u;c[a],c[b]=c[b],c[a];c[u-1]=c[u+1]=1;"*q)
+ exec("a,b=d=j();u+=u in d and a+b-2*u;c[a],c[b]=c[b],c[a];c[u-1]=c[u+1]=1"*q)
```

The semicolon separates adjacent repetitions of the generated command string.
It is opaque to the extractor's ordinary syntactic counts. The archive records
different execution outcomes, but no preserved official inputs or Python 2
judge are available here to reproduce those exact outcomes. We therefore code
this as `literal_loss` and `data_flow_loss` only for the observable source
distinction; the cause of the differing archived statuses remains unverified.

## Real collision 2: integer width and data-dependent behavior

CodeNet submissions `codenet/s240048660` (`accepted`) and
`codenet/s167915187` (`incorrect_output`) share task `codenet:p03515` and an
identical 70-coordinate vector. Their only source difference is:

```diff
- int64 weight=binaryTreeEdge[i].c;
+ int weight=binaryTreeEdge[i].c;
```

The representation counts a declaration in each source but does not encode
the declared type. Narrowing may change behavior for large edge weights; that
is a plausible explanation, not an independently verified root cause. The
archived outcome labels are the evidence for the different observed statuses.
This case is coded `language_semantics` and `unknown` for causal mechanism
pending a task input witness.

## Real collision 3: different injection categories within one task

DebugBench `debugbench/107` (published category `multiple error`) and
`debugbench/723` (`reference error`) are C++ variants of the same task,
`leetcode:minimum-operations-to-make-the-array-increasing`. Their 70-coordinate
vectors are identical with 60 non-NA coordinates. One introduces an additional
`undefinedNumbers` vector and malformed `undef$inedNumbers` reference; the
other uses `nums[$i]`. These published labels describe benchmark injection
categories, not independently adjudicated mechanisms. The pair shows that
exact structural counts can coincide across distinct injected source edits.
No execution witness is claimed for this pair.

## Sampled classification contrast 1: source vector correct, lexical wrong

Seed-42 held-out DebugBench `debugbench/1192` is a C++ binary-exponentiation
routine labeled `logic error` by the injection archive. The buggy loop assigns
`n=1` where the recorded correction shifts `n>>=1`. With positive `n`, the
assignment can prevent loop termination; this follows from the displayed code,
but we have not rerun the benchmark harness. RepairPrint predicts the native
category correctly (maximum class probability 0.471), while token TF-IDF
predicts `multiple error` (0.348). The extractor counts three store operators
in the buggy source versus two in the corrected source. This is an association
with source form, not evidence that the classifier localized the erroneous
assignment. The retrospective difference uses the correction and is
unavailable in source-only inference.

Seed-42 held-out `debugbench/2099` is a Java age-counting method. The published
`logic error` sample counts an age when `a<60`, while its recorded fix uses
`a>60`. The vector changes from two to one `less` operator and from zero to
one `greater` operator across the pair. RepairPrint predicts `logic error`
(maximum probability 0.289), whereas TF-IDF predicts `multiple error`
(0.285). Both predictions have low maximum probability; the example supports
only a narrow statement about observed category discrimination.

## Sampled classification contrast 2: lexical correct, source vector wrong

Seed-42 held-out `debugbench/37` is a C++ prime-arrangements solution. Its
published `logic error` changes the factorial recursion from `fact(n-1)` to
`fact(n+1)`. The source vector records one `add` in the buggy source and none
after correction, but the `subtract` count also shifts from two to three.
Token TF-IDF predicts the native category (maximum probability 0.281), while
RepairPrint predicts `reference error` (0.357). The code suggests increasing
recursion as a plausible failure mechanism, but no behavioral witness was
executed for this sampled case. Operator counts alone do not encode which
operand and call site carries the change.

Seed-42 held-out `debugbench/328` is labeled `syntax error`. Its C++ method is
wholly inside a block comment, leaving an empty class; the recorded correction
uncomments the method. Tree-sitter reports no parser error for the buggy class,
and RepairPrint counts zero functions and branches where the corrected source
has one function and three branches. RepairPrint predicts `reference error`
(maximum probability 0.305); TF-IDF predicts the published category (0.398).
This illustrates a construct boundary: a program may parse successfully yet
fail to supply the method expected by an external task harness. The native
injection label should not be read as an independently verified parser error.

## Constructed executable witnesses

The trusted constructed pairs `return x+1` versus `return x+2` and
`return x-y` versus `return y-x` have identical extracted vectors. The
accompanying script executes them in Bubblewrap against the same assertions;
the originals pass and variants fail. These establish the mathematical
possibility of literal and operand-role loss, while the real cases above show
that mixed-label collisions occur in archived datasets.

## External real-defect collision: Defects4J Lang-6

The pinned Defects4J `Lang` bug 6 changes one argument in
`CharSequenceTranslator.java`:

```diff
- pos += Character.charCount(Character.codePointAt(input, pt));
+ pos += Character.charCount(Character.codePointAt(input, pos));
```

The full pre-fix and post-fix Java files have identical RepairPrint vectors,
with no parser errors. The edit changes which position is read while traversing
the input, a variable-role and data-dependency distinction absent from counts.
Defects4J supplies a documented buggy/fixed revision pair and trigger-test
metadata. We have not rerun that historical test suite, so the specific
behavioral witness is pending. This is one of twelve changed Java files from
the first twelve active Lang bugs in the external source study; selection was
deterministic by bug ID rather than chosen for a favorable collision rate.

## Remaining case analysis

All 180 case identifiers and selection strata are in `qualitative_cases.csv`.
Twenty real collision pairs are exported, with original-source hashes, under
`qualitative_case_programs/real_collisions/`. Twenty sampled Python repair
cases, including every candidate and test status for the no-example and
normalized arms, are exported under `qualitative_case_programs/repair_cases/`.
Retrieval rank cases and the remaining repair candidates still require coding;
no failure-taxonomy prevalence is reported.

## Sampled repair contrast: no example succeeds, retrieval fails

Frozen sample case 1 is HumanEvalFix `Python/99`, a closest-integer task. The
buggy source uses `floor(num)` for positive half-integers and `ceil(num)` for
negative half-integers, contrary to the stated away-from-zero tie rule. The
no-example first candidate edits these expressions to `floor(num + 0.5)` and
`ceil(num - 0.5)`; all five no-example candidates pass the official local
suite. RepairPrint retrieval supplies a Java `orderlyQueue` example whose fix
changes `substring(2)+charAt(1)` to `substring(1)+charAt(0)`. The retrieved
first candidate leaves the target's two rounding expressions unchanged; all
five retrieved candidates fail the local suite. The generated code itself
shows an omitted target correction, while any claim about the model's internal
attention or copying would be speculative. The prompts contain 309 and 669
tokens respectively, below the 1,536-token query-context cap; this particular
contrast cannot be explained by recorded target-context truncation. See
`repair_cases/case_001/` for complete source, specification, tests, candidate
files, and status/provenance metadata.

## Sampled repair contrast: retrieval succeeds, no example fails

Frozen sample case 7 is HumanEvalFix `Python/40`, a three-sum-to-zero task.
The buggy source begins the outer loop at index 1, excluding the first list
element. The no-example first candidate replaces the algorithm with a
two-pointer scan on an unsorted list; all five no-example candidates fail the
local suite. RepairPrint retrieves a C++ `isPossibleDivide` example whose
correction extends a loop bound from `first+k-1` to `first+k` (along with
other edits). The retrieved first candidate keeps the original nested-loop
algorithm and starts the outer loop at 0; all five retrieved candidates pass.
The generated source demonstrates a successful target edit and a potentially
transferable boundary pattern. It does not establish that the retrieved
example caused the model to choose that edit. The prompts contain 261 and 499
tokens respectively. Full artifacts are in `repair_cases/case_007/`.

## Sampled both-success and both-failure checks

Case 11 (`Python/146`) concerns a mistaken allowed-digit tuple containing 2.
The no-example arm corrects it to `(1, 3, 5, 7, 9)` and passes all five local
tests. The retrieved arm also removes 2, using a list in its first candidate;
three of its five candidates pass. The retrieved Java example concerns row
maximum counts and has no verified mechanism match. Case 16 (`Python/113`)
fails all five candidates in both arms. Its string-formatting obligation and
existing source are unusual; the current review has not established why the
generated candidates fail, so its code remains `unknown` pending test-level
inspection. These checks prevent the narrative from resting only on one-sided
contrasts.
