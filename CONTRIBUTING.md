# Contributing to MicroDuck

Run `uv sync --frozen` and `.venv/bin/python -m unittest discover -s tests -q` before proposing changes. Use `.venv/bin/ruff check .` for static checks. Keep exploratory runs under the ignored `build/` directory.

For changes to simulation or control, report the simulator version, hardware, seeds, trial count and failure cases. Compare controllers on identical initial conditions. Separate candidate selection from evaluation. Keep measured data, replay footage and illustrative renders clearly labeled.

## Local release checks

1. Run `.venv/bin/python -m tools.export_model` to regenerate the CPU model and check numerical parity.
2. Run `.venv/bin/python huggingface/inference.py` to exercise the standalone example.
3. Run `.venv/bin/python -m tools.package_model` to build `build/huggingface.zip`. Extract the archive and check `sha256sum -c SHA256SUMS`. Publish the extracted contents at the model repository root.
4. Run `./tools/preview.sh` with FFmpeg to recreate the seven-second GIF from the recorded benchmark.
5. Check attribution and redistribution terms in [THIRD_PARTY.md](THIRD_PARTY.md), especially for the meshes and external policies. Keep credentials, run directories and local virtual environments out of version control.

The Git repository contains the simulator project. The model archive contains only inference files, a model card, an example, a metrics file, the project license and file checksums.
