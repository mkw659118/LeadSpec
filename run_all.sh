#!/usr/bin/env bash
# Full fresh run unless --smoke, --plan or --resume is explicitly requested.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${LEADSPEC_THREADS:-1}" MKL_NUM_THREADS="${LEADSPEC_THREADS:-1}"
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Respect an explicit interpreter. Otherwise prefer the current virtual environment.
if [[ -n "${PYTHON:-}" ]]; then
    candidates=("$PYTHON")
else
    candidates=()
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        candidates+=("$VIRTUAL_ENV/bin/python")
    fi
    if [[ -n "${CONDA_PREFIX:-}" ]]; then
        candidates+=("$CONDA_PREFIX/bin/python")
    fi
    candidates+=(python3 python)
fi

for candidate in "${candidates[@]}"; do
    if interpreter=$(type -P -- "$candidate") &&
       "$interpreter" -B -c 'import sys; sys.exit(sys.version_info < (3, 8))'; then
        printf '[LeadSpec] Python = %s\n' "$interpreter"
        exec "$interpreter" -B -u run_train.py --mode leadspec-paper "$@"
    fi
done

printf 'No usable Python 3.8+ interpreter found. Tried: %s\n' "${candidates[*]}" >&2
printf '%s\n' 'Activate the environment with PyTorch, or set PYTHON=/path/to/env/bin/python and retry.' >&2
exit 127
