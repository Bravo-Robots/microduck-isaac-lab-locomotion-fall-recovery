#!/usr/bin/env bash
# Keep Kit's bundled Python and the locomotion environment isolated.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
kit_python="${ISAAC_PYTHON:-$HOME/env_isaaclab/bin/python}"
export EXP_PATH="$("$kit_python" -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("isaacsim").origin).parent/"apps")')"
if [[ ! -x .venv/bin/python ]]; then uv sync --frozen; fi
.venv/bin/python -m rtx.prepare
tempdir=$(mktemp -d)
export DUCK_SOCKET="$tempdir/kit.sock"
"$kit_python" -u rtx/kit.py >build/rtx/kit.log 2>&1 &
kit_pid=$!
cleanup() {
  if [[ -S "$DUCK_SOCKET" ]]; then
    timeout 4 .venv/bin/python -c 'from rtx.link import connect;connect().send_bytes(b"\"quit\"")' || true
  else
    kill "$kit_pid" 2>/dev/null || true
  fi
  wait "$kit_pid" || true
  rm -f "$DUCK_SOCKET"
  rmdir "$tempdir"
}
trap cleanup EXIT
for ((i=0;i<600;i++)); do
    if [[ -S "$DUCK_SOCKET" ]]; then
        if [[ ${1:-} == --benchmark ]]; then
            .venv/bin/python -m rtx.benchmark
        else
            .venv/bin/python -m rtx.run "$@"
        fi
        exit 0
    fi
    if ! kill -0 "$kit_pid" 2>/dev/null; then break; fi
    sleep .5
done
tail -30 build/rtx/kit.log
exit 1
