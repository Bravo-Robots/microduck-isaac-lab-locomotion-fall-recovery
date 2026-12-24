#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
out=$(mktemp -d build/curriculum-XXXXXXXX)
echo "$out"
cp models/curriculum/*.json "$out/"
exec ./lab.sh --curriculum --evaluate --envs 384 --seed 237 --output "$out"
