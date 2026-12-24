#!/usr/bin/env bash
# Keep the signed-slope reference immutable. Learn corrections only after landing.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
out=$1
profile=$2
mkdir -p "$out"
cp models/curriculum/*.json models/contact/contact.json models/landing/landing.pt "$out"
cp "$profile" "$out/stance.json"
run_ppo_stage() {
    local tag=$1
    shift
    ./lab.sh --curriculum --stage stance --stance-ppo --output "$out" "$@" 2>&1 | tee "$out/$tag.log"
    grep -qx COMPLETE "$out/$tag.log"
}
run_ppo_stage train --envs 256 --updates 12 --seed 4204
run_ppo_stage eval --evaluate --envs 1536 --seed 4203
.venv/bin/python -m lab.stance_report "$out"
.venv/bin/python -m lab.reliability "$out"
