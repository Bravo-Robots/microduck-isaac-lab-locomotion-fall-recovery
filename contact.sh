#!/usr/bin/env bash
# Keep evaluation artifacts separate from both training and prior benchmarks.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
out=$(mktemp -d build/contact-XXXXXXXX)
echo "$out"
cp models/curriculum/*.json "$out/"
run=(./lab.sh --curriculum --stage contact --output "$out")
case "${1:-eval}" in
  train)
    "${run[@]}" --envs 256 --seed 83 --updates 8
    cp "$out/contact.json" "$out/warm.json"
    "${run[@]}" --sustain --envs 256 --seed 155 --updates 5 ;;
  side)
    cp models/contact/contact.json "$out/"
    exec "${run[@]}" --evaluate --landing-only --envs 384 --seed 672 ;;
  taper)
    cp evidence/contact/taper/contact.json "$out/"
    exec "${run[@]}" --evaluate --landing-only --envs 384 --seed 512 ;;
  eval) cp models/contact/contact.json "$out/" ;;
  *) echo "Usage: $0 [train|eval|side|taper]" >&2; exit 2 ;;
esac
exec "${run[@]}" --evaluate --envs 384 --seed 237
