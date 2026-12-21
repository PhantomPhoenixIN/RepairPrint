#!/bin/bash
# Run manually in the Jupyter terminal. Never replaces an existing environment.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target_env="${1:-$project_root/env-reproduction}"
if [ -e "$target_env" ]; then
  echo "Refusing to replace existing environment: $target_env" >&2
  exit 1
fi
mkdir -p "$project_root/logs/master_20261221"
exec > >(tee -a "$project_root/logs/master_20261221/environment_install.log") 2>&1
trap 'echo "RUN_STATUS=FAILED line=$LINENO" >&2' ERR
python3.11 -m venv "$target_env"
"$target_env/bin/python" -m pip install -r "$project_root/requirements-lock.txt"
"$target_env/bin/python" -m pip check
"$target_env/bin/python" -c 'import sys,pyarrow,numpy,sklearn; print(sys.version); print(pyarrow.__version__, numpy.__version__, sklearn.__version__)'
echo "RUN_STATUS=SUCCESS scope=CPU_environment_only"
