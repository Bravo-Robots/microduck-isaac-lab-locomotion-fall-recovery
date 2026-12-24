#!/usr/bin/env bash
# Real-time excerpt from the recorded benchmark. No interpolation.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p docs/media
ffmpeg -v error -y -threads 2 -ss 21 -t 7 -i evidence/snapshot/replay.mp4 -filter_complex_threads 2 \
  -filter_complex 'fps=10,scale=720:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=bayer:bayer_scale=4' \
  -loop 0 docs/media/demo.gif
