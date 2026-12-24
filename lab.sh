#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export DUCK_BALANCE=1 DUCK_FREE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p build/rtx
if [[ ! -s build/rtx/rig.npz ]]; then .venv/bin/python -m native.prepare; fi
exec "${ISAAC_PYTHON:-$HOME/env_isaaclab/bin/python}" -u lab/train.py --headless --device cuda:0 "$@"
