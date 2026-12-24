#!/usr/bin/env bash
# Keep Isaac Sim and the control client in independent Python environments.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl DUCK_PHYSX=1
export COURSE=objects
if [[ ${1:-} == --people ]]; then export COURSE=standard; shift; fi
if [[ ${1:-} == --blocked ]]; then export COURSE=blocked; shift; fi
for option in "$@"; do
    if [[ "$option" == --cinema ]]; then export DUCK_HD=1; fi
done
kit_python="${ISAAC_PYTHON:-$HOME/env_isaaclab/bin/python}"
export EXP_PATH="$("$kit_python" -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("isaacsim").origin).parent/"apps")')"
if [[ ! -x .venv/bin/python ]]; then uv sync --frozen; fi
mkdir -p build/rtx
if [[ ! -s build/rtx/boards.jpg || native/maple.py -nt build/rtx/boards.jpg ]]; then .venv/bin/python -m native.maple; fi
if [[ ! -s build/rtx/scene.npz || ! -s build/rtx/maple.png || rtx/prepare.py -nt build/rtx/scene.npz ]]; then
    .venv/bin/python -m rtx.prepare
fi
if [[ ! -s build/rtx/rig.npz || native/prepare.py -nt build/rtx/rig.npz ]]; then
    .venv/bin/python -m native.prepare
fi
if [[ ${1:-} == --train-contact ]]; then export DUCK_STRESS=1 DUCK_TRAIN="${DUCK_TRAIN:-1}"; exec "$kit_python" -u rtx/directions.py; fi
if [[ ${1:-} == --stress && ${DUCK_BALANCE:-0} == 1 ]]; then export DUCK_STRESS=1; exec "$kit_python" -u rtx/directions.py; fi
if [[ ${1:-} == --sweep && ${DUCK_BALANCE:-0} == 1 ]]; then exec "$kit_python" -u rtx/directions.py; fi
tempdir=$(mktemp -d)
export DUCK_SOCKET="$tempdir/kit.sock"
if [[ ${DUCK_STREAM:-0} == 1 ]]; then
    export DUCK_DYNAMICS="$tempdir/dynamics.sock" DUCK_HZ=30
    DUCK_WORKER=1 "$kit_python" -u rtx/dynamics.py >build/rtx/dynamics.log 2>&1 &
    dynamics_pid=$!
fi
"$kit_python" -u rtx/kit.py >build/rtx/native.log 2>&1 &
kit_pid=$!
cleanup() {
  for i in {1..20}; do
    if ! kill -0 "$kit_pid" 2>/dev/null; then break; fi
    sleep .25
  done
  kill "$kit_pid" 2>/dev/null || true
  wait "$kit_pid" || true
  if [[ -n ${dynamics_pid:-} ]]; then
    kill "$dynamics_pid" 2>/dev/null || true
    wait "$dynamics_pid" || true
    rm -f "$DUCK_DYNAMICS" "$DUCK_DYNAMICS.cmd"
  fi
  rm -f "$DUCK_SOCKET" "$tempdir/kit.frames"
  rmdir "$tempdir"
}
trap cleanup EXIT
for ((i=0;i<600;i++)); do
    if [[ -S "$DUCK_SOCKET" ]]; then
        .venv/bin/python -m native.run --course "$COURSE" "$@"
        exit 0
    fi
    if ! kill -0 "$kit_pid" 2>/dev/null; then break; fi
    sleep .5
done
tail -30 build/rtx/native.log
exit 1
