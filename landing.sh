#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
out=$(mktemp -d build/landing-XXXXXXXX)
echo "$out"
cp models/curriculum/*.json models/contact/contact.json "$out/"
run=(./lab.sh --curriculum --output "$out")
stage=landing
case "${1:-eval}" in
  train) "${run[@]}" --stage landing --envs 256 --updates 8 --seed 844 ;;
  eval) cp models/landing/landing.pt "$out/" ;;
  baseline) stage=contact ;;
  paired)
    cp models/landing/landing.pt "$out/"
    "${run[@]}" --stage landing --paired-grades --evaluate --envs 768 --seed 1201
    exec .venv/bin/python -m lab.landing_audit "$out" ;;
  focus)
    cp models/landing/landing.pt "$out/"
    "${run[@]}" --stage landing --focus-first --envs 256 --updates 6 --seed 455
    "${run[@]}" --stage landing --focus-first --evaluate --envs 384 --seed 1605
    exec .venv/bin/python -m lab.landing_audit "$out" ;;
  *) echo "Usage: $0 [train|eval|baseline|paired|focus]" >&2; exit 2 ;;
esac
"${run[@]}" --stage "$stage" --both-sides --evaluate --envs 512 --seed 981
.venv/bin/python -m lab.landing_audit "$out"
