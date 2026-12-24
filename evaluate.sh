#!/usr/bin/env bash
# Evaluate the frozen snapshot without touching the ongoing training run.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
mkdir -p build
out=$(mktemp -d build/eval-XXXXXXXX)
cp models/curriculum/*.json models/contact/contact.json models/landing/landing.pt "$out/"
cp models/population/round-5.json "$out/stance.json"
./lab.sh --curriculum --stage stance --evaluate --envs "${ENVS:-1536}" --seed "${SEED:-6025}" --output "$out" 2>&1 | tee "$out/run.log"
grep -qx COMPLETE "$out/run.log"
.venv/bin/python -m lab.stance_report "$out"
.venv/bin/python -m lab.reliability "$out"
echo "$out"
