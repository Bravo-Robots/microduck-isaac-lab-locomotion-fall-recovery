# MicroDuck in Isaac Lab

[![MicroDuck in Isaac Lab](docs/media/demo.gif)](evidence/snapshot/replay.mp4)

Can a fallen biped roll onto its feet, stabilize and walk across a 15° slope? Inspect the loaded foot and slip indicators in the replay.

The reference snapshot contains **659 walking passes in 1,536 trials** across four side and slope combinations. Only **210** passed without sustained slip. Later candidates are reported separately.

[Full guide](docs/FULL_GUIDE.md) · [Watch the replay](evidence/snapshot/replay.mp4) · [Experiment details](docs/ANTICIPATION.md) · [Español](README.es.md)

## Quickstart

Use Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root. Rendering needs OpenGL or EGL.

```bash
unset PYTHONPATH
uv sync --frozen
.venv/bin/python -m lab.reliability evidence/snapshot
```

## Tasks

- [What worked](docs/FULL_GUIDE.md#what-worked)
- [Reproduce the benchmark](docs/FULL_GUIDE.md#reproduce-the-benchmark)
- [How the controller works](docs/FULL_GUIDE.md#how-the-controller-works)
- [Project mirrors](docs/FULL_GUIDE.md#project-mirrors)
- [Reuse and attribution](docs/FULL_GUIDE.md#reuse-and-attribution)

## Model and control

Isaac Lab simulates the contacts in PhysX. The offline audit uses saved states and runs without launching Isaac Sim. Fresh trials require the simulation environment.

## Evaluation in simulation

| Starting side and slope | Walking passes |
|---|---:|
| Side 1, +15° | 217/384 |
| Side 1, −15° | 261/384 |
| Side 2, +15° | 157/384 |
| Side 2, −15° | 24/384 |

## Project structure

| Area | File |
|---|---|
| Source | [`lab/reliability.py`](lab/reliability.py) |
| Run | [`population.sh`](population.sh) |
| Run | [`tools/export_model.py`](tools/export_model.py) |
| Tests | [`tests/test_contact.py`](tests/test_contact.py) |
| Documentation | [`README.es.md`](README.es.md) |

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -q
```

## Related projects

**Author** · [Bravo Robots](https://github.com/Bravo-Robots)

[Microduck RL by Pollen Robotics](https://github.com/pollen-robotics/microduck_rl)

## License and credits

[LICENSE](LICENSE) · [THIRD_PARTY.md](THIRD_PARTY.md)
