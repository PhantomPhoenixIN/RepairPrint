# Decoder-v1 results are invalid

The original GPU process exited successfully, but a subsequent exhaustive audit found **256,273/256,273 embedding vectors entirely NaN**. The first pilot lacked a finite-value gate. Generic median imputation converted these empty neural inputs into constant classifier inputs.

Do not interpret `qwen_decoder` scores or bootstrap contrasts derived from `qwen_decoder_512` as evidence about decoder representation effectiveness. Those artifacts remain available as execution history. Other representations' predictions are unaffected by this particular defect. Execution completion and scientific validity are distinct.

The entire v1 cache, pilot arrays, receipts and downstream predictions are preserved. `04_representation_baselines/decoder_v1_cache_audit/complete.json` records the full audit; `decoder_v1_validity.json` records the invalidation. The first retrieval preparation was invalidated before new GPU generation and is retained under a directory ending `invalid_decoder_93228`.

A separately versioned numerical pilot compares float16/bfloat16 and eager/SDPA forward passes with a float32 reference. The new cache is released only after a finite-value/unit-norm and agreement gate; dependent classifiers and retrieval selection must be rebuilt. Until those gates pass, no corrected effectiveness result is claimed. The exact numerical root cause is not yet established.

`controlled_cluster_bootstrap_v1` contains invalid decoder contrasts alongside usable lexical contrasts. Its v2 successor excludes every v1 decoder contrast and pairs corrected decoder predictions only after exact test membership checks. All analyses remain exploratory.
