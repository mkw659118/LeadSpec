#!/usr/bin/env bash
# Independent rerun of the eleven Table II baselines. No full_01 settings are changed.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Keep a queued run out of Python, PyTorch and CUDA until the other run has
# successfully finished. The Python entry point then checks the marker identity.
wait_first=0
for arg in "$@"; do
    case "$arg" in
        --after-full-01) wait_first=1 ;;
        --plan|-h|--help) wait_first=0; break ;;
    esac
done
if (( wait_first )); then
    if [[ ! -f results/full_01/protocol.json ]]; then
        echo 'Cannot find results/full_01/protocol.json. Check the working tree.' >&2
        exit 1
    fi
    echo '[Table II] Waiting for results/full_01/SUCCESS.json. No GPU in use by this job.'
    until [[ -f results/full_01/SUCCESS.json ]]; do sleep 60; done
fi

candidates=()
if [[ -n "${PYTHON:-}" ]]; then
    candidates=("$PYTHON")
else
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then candidates+=("$VIRTUAL_ENV/bin/python"); fi
    if [[ -n "${CONDA_PREFIX:-}" ]]; then candidates+=("$CONDA_PREFIX/bin/python"); fi
    candidates+=(python3 python)
fi
for candidate in "${candidates[@]}"; do
    if interpreter=$(type -P -- "$candidate") &&
            "$interpreter" -B -c 'import sys; sys.exit(sys.version_info < (3, 8))'; then
        echo "[Table II] Python = $interpreter"
        exec "$interpreter" -B -u script/run_table2.py "$@"
    fi
done
echo 'Activate the extreme environment or set PYTHON to its Python executable.' >&2
exit 127
