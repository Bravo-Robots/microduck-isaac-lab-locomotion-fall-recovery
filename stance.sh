#!/usr/bin/env bash
# Keep calibration, model selection and held-out comparisons in separate directories.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
out=$(mktemp -d build/stance-XXXXXXXX)
echo "$out"
prepare_stance_run() {
    mkdir -p "$1"
    cp models/curriculum/*.json models/contact/contact.json models/landing/landing.pt "$1/"
}
prepare_stance_run "$out"
# Some Kit shutdown paths can exit with status zero after an exception.
# Require the completion record from this invocation before using its output.
run_stance_checked() {
    local log
    log=$(mktemp "$out/run-XXXXXXXX.log")
    ./lab.sh --curriculum --stage "$@" 2>&1 | tee "$log"
    grep -qx COMPLETE "$log" || { echo "Incomplete simulation, see $log" >&2; return 1; }
}
run=(run_stance_checked stance)
flags=(--envs 1536 --seed 9793)
case "${1:-eval}" in
  train)
    for name in posture repeat stride; do prepare_stance_run "$out/$name"; done
    "${run[@]}" --envs 256 --updates 9 --seed 571 --output "$out/posture"
    "${run[@]}" --robust-stance --envs 320 --updates 12 --seed 572 --output "$out/repeat"
    cp "$out/posture/stance.json" "$out/stride/seed.json"
    "${run[@]}" --envs 320 --updates 8 --seed 573 --output "$out/stride"
    for name in posture repeat stride; do cp "$out/$name/stance.json" "$out/$name.json"; done
    "${run[@]}" --screen-stance --envs 720 --seed 574 --output "$out"
    for name in endurance downhill; do
      prepare_stance_run "$out/$name"
      cp "$out/stance.json" "$out/$name/start.json"
    done
    "${run[@]}" --endurance --envs 320 --seed 811 --updates 7 --output "$out/endurance"
    "${run[@]}" --downhill --envs 192 --seed 813 --updates 12 --output "$out/downhill"
    .venv/bin/python -m lab.assemble_stance "$out/endurance/stance.json" "$out/downhill/stance.json" "$out/stance.json" ;;
  polish|polished|latest|reference)
    flags=(--envs 1536 --seed 6207)
    cp models/stance/final.json "$out/start.json"
    if [[ "$1" == polish ]]; then
      "${run[@]}" --polish --envs 384 --updates 8 --seed 977 --output "$out"
      cp "$out/stance.json" "$out/polish.json"
      cp models/stance/{posture,repeat,stride}.json "$out/"
      "${run[@]}" --screen-stance --envs 720 --seed 978 --output "$out"
    elif [[ "$1" == latest ]]; then
      cp models/stance/polish.json "$out/stance.json"
    elif [[ "$1" == polished ]]; then
      cp models/stance/polished.json "$out/stance.json"
    else
      cp "$out/start.json" "$out/stance.json"
    fi ;;
  settle|settled|control|release)
    flags=(--envs 1536 --seed 7609)
    cp models/stance/polished.json "$out/start.json"
    if [[ "$1" == settle ]]; then
      "${run[@]}" --settle --envs 256 --updates 13 --seed 3301 --output "$out"
      cp "$out/stance.json" "$out/settle.json"
      "${run[@]}" --screen-stance --envs 640 --seed 3302 --output "$out"
    elif [[ "$1" == release ]]; then
      cp models/stance/cadence.json "$out/stance.json"
    elif [[ "$1" == settled ]]; then
      cp models/stance/settled.json "$out/stance.json"
    else
      cp "$out/start.json" "$out/stance.json"
    fi ;;
  specialist|specialist-test|specialist-control)
    flags=(--envs 384 --seed 8071 --landing-only)
    cp models/stance/settled.json "$out/start.json"
    if [[ "$1" == specialist ]]; then
      "${run[@]}" --downhill --second-side --envs 160 --updates 10 --seed 3303 --output "$out"
    elif [[ "$1" == specialist-test ]]; then
      cp models/stance/specialist.json "$out/stance.json"
    else
      cp "$out/start.json" "$out/stance.json"
    fi ;;
  cadence|cadence-test|cadence-control)
    flags=(--envs 384 --seed 9017 --landing-only)
    cp models/stance/specialist.json "$out/start.json"
    if [[ "$1" == cadence ]]; then
      "${run[@]}" --cadence --downhill --envs 320 --seed 3304 --output "$out"
    elif [[ "$1" == cadence-test ]]; then
      cp models/stance/cadence.json "$out/stance.json"
    else
      cp "$out/start.json" "$out/stance.json"
    fi ;;
  eval) cp models/stance/final.json "$out/stance.json" ;;
  screen) cp models/stance/stance.json "$out/"; flags=(--envs 1024 --seed 4319) ;;
  baseline) run=(run_stance_checked landing) ;;
  *) echo "Usage: $0 [train|eval|baseline|screen|polish|polished|latest|reference|settle|settled|control|specialist|specialist-test|specialist-control|cadence|cadence-test|cadence-control|release]" >&2; exit 2 ;;
esac
"${run[@]}" --evaluate "${flags[@]}" --output "$out"
.venv/bin/python -m lab.landing_audit "$out"

.venv/bin/python -m lab.stance_report "$out"
