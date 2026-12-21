#!/bin/bash
# Offline CPU smoke test of revision artifacts and manuscript build.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD/tests"
.venv/bin/python - <<'PY'
import test_revision_extractor as tests
for name in sorted(name for name in dir(tests) if name.startswith('test_')):
    getattr(tests, name)()
    print('PASS', name)
import test_representation_v2 as corrected
for name in sorted(name for name in dir(corrected) if name.startswith('test_')):
    getattr(corrected, name)()
    print('PASS', name)
PY
.venv/bin/python qualitative_case_programs/constructed_collision_witnesses.py
.venv/bin/python scripts/revision_verified_mutations.py
.venv/bin/python scripts/revision_operator_validation.py
.venv/bin/python scripts/revision_context_validation.py
.venv/bin/python scripts/revision_construct_validation.py
.venv/bin/python scripts/revision_construct_validation.py --corrected
.venv/bin/python scripts/revision_validity_validation.py
.venv/bin/python scripts/revision_validity_validation.py --corrected
.venv/bin/python scripts/revision_feature_manifest.py
.venv/bin/python scripts/revision_feature_manifest.py --corrected
.venv/bin/python scripts/revision_audit.py
.venv/bin/python scripts/revision_theory_table.py
.venv/bin/python scripts/revision_controls_table.py
.venv/bin/python scripts/revision_repair_table.py
.venv/bin/python scripts/revision_nonlinear_table.py
.venv/bin/python scripts/revision_prompt_analysis.py
.venv/bin/python scripts/revision_prompt_table.py
.venv/bin/python scripts/revision_second_generator_table.py
.venv/bin/python scripts/revision_hybrid_gpu_reconcile.py
.venv/bin/python scripts/revision_extractor_impact_report.py
.venv/bin/python scripts/revision_qualitative_codebook_audit.py
.venv/bin/python scripts/build_appendix.py
(
    cd paper
    pdflatex -interaction=nonstopmode -halt-on-error main.tex >/tmp/repairprint_smoke_tex.log
    bibtex main >/tmp/repairprint_smoke_bib.log
    pdflatex -interaction=nonstopmode -halt-on-error main.tex >/tmp/repairprint_smoke_tex.log
    pdflatex -interaction=nonstopmode -halt-on-error main.tex >/tmp/repairprint_smoke_tex.log
)
echo "RepairPrint revision smoke checks passed; two frozen v1 extractor discrepancies remain"
