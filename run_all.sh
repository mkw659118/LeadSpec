#!/usr/bin/env bash
# Full fresh run unless --smoke, --plan or --resume is explicitly requested.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${LEADSPEC_THREADS:-1}" MKL_NUM_THREADS="${LEADSPEC_THREADS:-1}"
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "${PYTHON:-python}" -B -u run_train.py --mode leadspec-paper "$@"
