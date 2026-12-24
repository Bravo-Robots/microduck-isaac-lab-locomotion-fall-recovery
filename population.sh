#!/usr/bin/env bash
# Independent seeds for population training, selection and paired evaluation.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
mkdir -p build
out=${1:-$(mktemp -d build/population-XXXXXXXX)}
seed=${2:-4201}
initial=${3:-models/stance/settled.json}
extra=()
size=1024
if [[ "${4:-}" == clean ]]; then extra=(--clean-support --target-negative); size=1536; fi
mkdir -p "$out/baseline"
echo "$out"
run_population_stage() {
    local dir=$1 log=$2
    shift 2
    cp models/curriculum/*.json models/contact/contact.json models/landing/landing.pt "$dir"
    ./lab.sh --curriculum --stage stance --output "$dir" "$@" 2>&1 | tee "$dir/$log.log"
    grep -qx COMPLETE "$dir/$log.log"
}
if [[ ! -s "$out/search.json" ]]; then
    cp "$initial" "$out/start.json"
    run_population_stage "$out" search --population "${extra[@]}" --envs "$size" --updates 12 --seed "$seed"
    cp "$out/stance.json" "$out/search.json"
fi
run_population_stage "$out" selection --playoff "${extra[@]}" --envs "$size" --updates 4 --seed "$((seed+1))"
for dir in "$out" "$out/baseline"; do
    if [[ "$dir" != "$out" ]]; then
        cp "$out/start.json" "$dir/stance.json"
    fi
    run_population_stage "$dir" test --evaluate --envs 1536 --seed "$((seed+2))"
    .venv/bin/python -m lab.stance_report "$dir"
done
.venv/bin/python -m lab.paired_stance "$out"
"${ISAAC_PYTHON:-$HOME/env_isaaclab/bin/python}" -m lab.stance_plot "$out"
.venv/bin/python -m lab.reliability "$out" "$out/baseline"
