#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
mkdir -p results/leadspec_backbones
python -u run_train.py --mode leadspec-backbones --device "${DEVICE:-auto}" "$@" 2>&1 | tee -a results/leadspec_backbones/train.log
