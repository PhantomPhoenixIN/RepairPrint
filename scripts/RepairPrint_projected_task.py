"""Execute one immutable matrix descriptor without shell interpolation."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    spec=json.loads(Path(sys.argv[1]).read_text())
    if spec.get('resume_check'):
        subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/RepairPrint_projection_resume_check.py')],check=True)
    result=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/RepairPrint_projection_matrix.py'),*spec['arguments']],cwd=ROOT)
    raise SystemExit(result.returncode)
