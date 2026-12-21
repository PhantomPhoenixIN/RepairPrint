# RepairPrint experiment summary

This report summarizes the frozen v1 analysis protocol. Dataset labels retain their native meanings; observed categories and outcomes do not establish human root causes.

## Classification

| Cohort | Method | Mean grouped holdout macro-F1 | Seeds |
| --- | --- | ---: | ---: |
| debugbench | normalized | 0.343 | 5 |
| debugbench | token_tfidf | 0.249 | 5 |
| debugbench | prior | 0.168 | 5 |
| debugbench | raw_ast | 0.296 | 5 |
| codenet | normalized | 0.143 | 5 |
| codenet | token_tfidf | 0.241 | 5 |
| codenet | prior | 0.085 | 5 |
| codenet | raw_ast | 0.129 | 5 |

The paired first-seed bootstrap contrasts are recorded in the source tables below.

## Cross-language retrieval

| Dataset | Method | MRR | Eligible / total queries | Zero relevant |
| --- | --- | ---: | ---: | ---: |
| debugbench | normalized | 0.310 | 741 / 752 | 11 |
| debugbench | random | 0.249 | 741 / 752 | 11 |
| debugbench | token_tfidf | 0.214 | 741 / 752 | 11 |
| quixbugs | normalized | 0.562 | 80 / 82 | 2 |
| quixbugs | random | 0.105 | 80 / 82 | 2 |
| quixbugs | token_tfidf | 0.859 | 80 / 82 | 2 |

## Test-executed repair

| Retrieval method | Queries | Candidates | Estimated pass@1 |
| --- | ---: | ---: | ---: |
| none | 164 | 820 | 0.539 |
| random | 164 | 820 | 0.407 |
| lexical | 164 | 820 | 0.370 |
| neural | 164 | 820 | 0.378 |
| normalized | 164 | 820 | 0.409 |
| hybrid | 164 | 820 | 0.395 |

| Paired contrast | Pass@1 difference | 95% interval |
| --- | ---: | ---: |
| normalized − none | -0.130 | [-0.187, -0.073] |
| normalized − lexical | 0.039 | [-0.009, 0.088] |
| normalized − neural | 0.030 | [-0.017, 0.076] |

## Observed-status transfer

| Protocol | Train | Test | Macro-F1 |
| --- | ---: | ---: | ---: |
| lomo_b_DeepSeekCoder | 45336 | 8502 | 0.433 |
| lomo_b_Qwen2.5-Coder | 41745 | 9145 | 0.340 |
| codenet_to_llmbugfix | 77402 | 17647 | 0.249 |
| llmbugfix_to_codenet | 87081 | 16080 | 0.192 |

## Scope and limitations

The frozen protocol states that H1, H3, H6, H8, and H9 require additional independent evidence for their full claims. This summary does not upgrade those claims.
The repair evaluation used 164 eligible Python queries. The benchmark validation table shows that C++ and Java canonical solutions failed compilation in this environment; those languages are not represented in the repair endpoint.
The full manuscript draft includes its technical appendix in paper/main.pdf. The paper bounds claims to the available evidence; independent validation of the broader H1, H3, H6, H8, and H9 claims remains future work.

## Source tables

- `results/debugbench/multiseed_results.csv` and `results/debugbench/statistical_significance.csv`
- `results/codenet/multiseed_results.csv` and `results/codenet/statistical_significance.csv`
- `results/retrieval/cross_language_retrieval_results.csv`
- `results/secondary_public/results.csv`
- `results/secondary_codenet/observed_status_transfer.csv` and `human_llm_effect_sizes.csv`
- `results/repair/downstream_repair_results.csv`, `paired_differences.csv`, and `benchmark_validation.csv`

Generated from experiment artifacts; values are rounded for display.
