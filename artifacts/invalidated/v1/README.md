# Invalidation of first DebugBench results

A source audit found 14 same-language exact-duplicate groups with conflicting
broad-category labels and 64 with conflicting subtype labels. The first analysis
used the first published row for an exact duplicate. Its category and subtype
predictions and retrieval aggregates are invalidated. This correction was
triggered by contradictory source labels. Features, split seeds, estimator, and
endpoints remain fixed. A deduplicated code identity remains in the extraction
corpus; its contradictory target is marked unavailable for the affected analysis.
GPU embeddings are unaffected because their source identities are unchanged.
