# Qualitative codebook v2

Apply codes to observed artifacts and cite a source span, behavioral witness,
or generated candidate whenever possible. Multiple codes may apply. Use
`unknown` where evidence is insufficient.

| Code | Inclusion rule | Exclusion rule |
|---|---|---|
| literal_loss | A changed numeric, string, or null value leaves the selected representation identical | Literal difference already captured by a designated coordinate |
| operand_order_loss | Reordered operands or references preserve feature counts but change observed behavior | Reordering is verified behavior preserving |
| operand_role_loss | Which expression supplies an operand matters to the observed edit, while coordinate counts do not encode that binding | Only an operator count differs and the operand relation is not identified |
| operator_role_loss | An operator is counted but its location or role within the task predicate is needed to interpret a source edit | The representation already encodes the relevant operator role or the task predicate is unavailable |
| algorithmic_context_loss | Source evidence shows that a local edit changes recursion, iteration, or algorithmic state in a way not specified by local counts | Only a different count is observed, with no identified algorithmic relation |
| variable_role_loss | Variable identity or role matters to the outcome but is absent from coordinates | Identity is irrelevant to the witnessed failure |
| data_flow_loss | Definition-use relation explains a failure and counts omit it | Relation was not checked |
| control_flow_ambiguity | Identical structural counts hide different reachability or order | Mere branch-count difference |
| parser_artifact | Recovery or validity coordinates materially differ and a parser error is observed | Parse signal inferred from label only |
| task_obligation | Same source pattern has different obligations across tasks | Obligation unspecified |
| task_semantics_loss | The source vector omits a task input/output condition needed to interpret the observed code | No task condition is available |
| task_obligation_loss | A program parses, but a required entry point or interface from the supplied task harness is absent | The relevant harness or interface obligation is not documented |
| label_ambiguity | Native category, mechanism, and observed behavior do not align clearly | A difficult prediction alone |
| retrieval_mismatch | Retrieved item satisfies stated relevance but repair action does not transfer | Relevance itself is unverified |
| repair_interference | Retrieval candidate changes code in a harmful way relative to no-example candidate | Inferred internal model attention without source evidence |
| language_semantics | Similar coordinates conceal verified language behavior differences | Mere syntax difference |
| type_loss | A declared or inferred type distinction changes while structural counts remain identical | Type difference has no plausible relevance to the task |
| generation_limit | A generated candidate introduces or retains a defect despite adequate target source and specification in the prompt | An internal model explanation inferred without candidate evidence |
| unknown | No supported explanation | A supported code above applies |

For repair, distinguish observed candidate edits from hypotheses about model
behavior. For controlled mutations, retain the mutation provenance and test
result. For historical fixes, avoid causal root-cause claims when the fix edits
multiple constructs.
