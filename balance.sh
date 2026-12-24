#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export DUCK_BALANCE=1
if [[ ${1:-} == --stream ]]; then export DUCK_STREAM=1 DUCK_PIPE="${DUCK_PIPE-1}"; shift; fi
if [[ ${1:-} == --angle ]]; then
    export DUCK_ANGLE="${2:?Indica los grados desde el eje +X}"
    export DUCK_PUSH="${DUCK_IMPULSE:-0.22}"
    shift 2
fi
if [[ ${1:-} == --push ]]; then
    export DUCK_PUSH=0.22
    shift
elif [[ ${1:-} == --push-back ]]; then
    export DUCK_PUSH=-0.22
    shift
fi
if [[ ! -d build/rtx/ort/onnxruntime ]]; then
    uv pip install --python "${ISAAC_PYTHON:-$HOME/env_isaaclab/bin/python}" --target build/rtx/ort --no-deps onnxruntime==1.23.2
fi
exec ./free.sh "$@"
