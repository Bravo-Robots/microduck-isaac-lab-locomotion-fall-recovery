#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
out=$(mktemp -d build/step50-XXXXXXXX)
echo "$out"
cp models/curriculum/*.json models/contact/contact.json models/landing/landing.pt "$out/"
run=(./lab.sh --curriculum --stage step --output "$out")
flags=(--both-sides --envs 512 --seed 981)
baseline=evidence/landing
case "${1:-eval}" in
  train) "${run[@]}" --envs 256 --updates 8 --seed 2077 ;;
  eval) cp models/step50/step.pt "$out/" ;;
  blind)
    cp models/step50/refined/step.pt "$out/"
    mkdir "$out/reference"
    cp "$out"/*.pt "$out"/*.json "$out/reference/"
    ./lab.sh --curriculum --stage landing --evaluate --both-sides --envs 768 --seed 3297 --output "$out/reference"
    baseline="$out/reference"
    flags=(--both-sides --hybrid --envs 768 --seed 3297) ;;
  refine)
    cp models/step50/step.pt "$out/"
    "${run[@]}" --refine-step --envs 256 --updates 5 --seed 2078 ;;
  refined) cp models/step50/refined/step.pt "$out/" ;;
  paired|refined-paired)
    if [[ "$1" == paired ]]; then cp models/step50/step.pt "$out/"; else cp models/step50/refined/step.pt "$out/"; fi
    flags=(--paired-grades --envs 768 --seed 1201)
    baseline=evidence/landing/paired ;;
  *) echo "Usage: $0 [train|eval|paired|refine|refined|refined-paired|blind]" >&2; exit 2 ;;
esac
"${run[@]}" --evaluate "${flags[@]}"
.venv/bin/python -m lab.step_audit "$out" "$baseline"
