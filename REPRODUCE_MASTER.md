# Reproducing the new audit

The existing project CPU environment is `.venv` (Python 3.11); the historical GPU environment is outside the project. A complete portable environment is **not yet established**. No dependencies were installed or replaced in this revision.

Run a new read-only audit into a **fresh output directory**:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHONPATH=src .venv/bin/python scripts/master_research_audit.py --output results/master_reproduction/01_audit
```

Use PBS for sustained runs; adapt the absolute root in `run_on_astra/RepairPrint_master_audit.pbs`. The PBS script reserves one successor, preserves completed stage outputs, cancels renewal on verified success or code failure, and leaves renewal for interruptions. The audit logs persist under `logs/master_20261221/` and each stage records hashes of its output files. Rerunning an unchanged audit validates those hashes before skipping stages. For changed inputs, use a new output directory; saved stages describe the recorded historical snapshot, not continuous validation of changing inputs.

The audit checks frozen protocol digests, executes original test functions/unittest cases, recomputes published v1 arithmetic from saved per-instance artifacts, verifies versioned cache/source hashes where recorded, and recomputes corrected classification scores from saved predictions. It does not retrain models, regenerate repairs, certify label validity or assert full functional correctness.

Do **not** use the old `scripts/revision_smoke.sh` as a read-only check: it invokes historical writers, including matrix and figure generation. Preserve old outputs and redirect/reimplement any needed reproduction first.

`installed_cpu_dependencies.csv`, `requirements-cpu-observed.txt`, `environment.json`, file inventory and receipts in the new output directory document the environment actually inspected. An observed lock is not proof of cross-platform compatibility. CUDA 11.8 support, all requested libraries, compiler/build dependencies, dataset/model licenses and complete acquisition manifests need verification before a fresh-host installation is advertised.

## Released prediction replay

The GitHub checkpoint includes the new v4 CodeNet prediction shards and their exact seed/method metadata. With the pinned CPU dependencies, replay their primary metrics without datasets or model weights:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/replay_released_metrics.py
```

This verifies arithmetic and changed-prediction counts for ten fits, not training reproducibility or label validity. GPU preflight was executed on an existing shared worker; its receipt is released with software/hardware metadata. The independent Java protocol, original disagreements, numeric-only heldout results and executed driver source snapshot are preserved. The original first-study driver is in commit `7bec413`; later driver changes add run-specific cache isolation and bounded floating-point confidence intervals.

The separate audit-corrected manuscript compiles from the `paper/` directory with `pdflatex main_master.tex`, `bibtex main_master`, then two further `pdflatex` passes. Required author-generated PDF figures are included. This draft remains scientifically incomplete.
