#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export DUCK_FREE=1 DUCK_SEED="${DUCK_SEED:-$RANDOM}"
export DUCK_HZ=10 DUCK_PACED=0
if [[ ${DUCK_BALANCE:-0} == 1 && ${DUCK_SYNC:-0} != 1 ]]; then export DUCK_HZ=20; fi
for arg in "$@"; do
    case "$arg" in
        --video|--cinema) export DUCK_HZ=20 ;;
        --people|--blocked) echo "Free base requires the ball course" >&2; exit 2 ;;
    esac
done
if [[ ${DUCK_BALANCE:-0} == 1 && ${DUCK_SYNC:-0} != 1 && " $* " != *" --video "* && " $* " != *" --cinema "* && " $* " != *" --test "* ]]; then
    export DUCK_PACED=1
fi
echo "PhysX free base | seed $DUCK_SEED"
exec ./physx.sh "$@"
