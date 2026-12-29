# MicroDuck in Isaac Lab · Bipedal locomotion and fall recovery on 15° slopes

**Author** · [Bravo Robots](https://github.com/Bravo-Robots)

**[Round 47](../docs/ANTICIPATION.md)** · On side 2 at −15°, the candidate passed 129 of 384 walking trials. Only 20 passed without sustained slip and none passed the strict slip test. The video and benchmark below cover the earlier round 5 controller.

[Hugging Face](https://huggingface.co/BravoRobots/microduck-isaac-lab-locomotion-fall-recovery) · [Español](../README.es.md) · [Watch all four trials](../evidence/snapshot/replay.mp4) · [Inspect the results](../evidence/snapshot/reliability.json) · [Model card](../huggingface/README.md)

Can a small biped roll off either side, transfer its weight onto its feet and walk across a slope? This repository tests that sequence in NVIDIA Isaac Lab with a free base, PhysX contacts and a learned landing controller.

[![MicroDuck rises from side 2 and walks across a negative 15-degree slope. The overlay shows phase, foot load and slip.](../docs/media/demo.gif)](../evidence/snapshot/replay.mp4)

**Selected success · side 2, −15°, trial 295.** Only 24 of 384 attempts passed in this condition. The video replays recorded PhysX transforms using MuJoCo meshes and cameras. It does not test the policy under MuJoCo dynamics.

## What worked

The frozen [round 5 controller](../models/population/round-5.json) completed **659 of 1,536 trials (42.9%)** on seed 6025. No trial stayed below the strict slip limit throughout the measured interval. The largest failure mode is the transition from standing to walking after a side 2 fall on a negative slope.

| Starting side | Cross slope | Stable ≥3 s | Walk passed | Pass rate | Passed without sustained slip |
|---|---:|---:|---:|---:|---:|
| 1 | +15° | 264 | 217 | 56.5% | 78 |
| 1 | −15° | 327 | 261 | 68.0% | 117 |
| 2 | +15° | 178 | 157 | 40.9% | 0 |
| 2 | −15° | 154 | 24 | 6.3% | 15 |
| **Total** | **384 per condition** | **923** | **659** | **42.9%** | **210** |

Each seven-second trial starts with a lateral fall and randomized roll. The robot travels **across** the slope. The controller knows the incline. The test does not establish uphill climbing, recovery from arbitrary poses or hardware safety.

- **Walk pass** requires more than 6 cm of forward progress in the first stable three seconds, at least three foot alternations, mean loaded slip below 3 cm/s and upright posture through the end.
- **Sustained slip** means five consecutive 50 Hz samples above 3 cm/s on the same loaded foot. The strict check rejects even one such sample. Foot speed is estimated at the lowest corner of each sole collider.
- **Foot alternation** requires two consecutive samples with the swing foot more than 2 mm clear and the opposite foot carrying over 0.15 N.

[Scoring code](../lab/report.py) · [Per-trial results](../evidence/snapshot/eval.json) · [Raw traces](../evidence/snapshot/eval.npz) · [Foot diagnostics](../evidence/snapshot/support.json)

## Reproduce the benchmark

### 1. Audit the saved data without Isaac Sim

Use Linux, Python 3.12, Git and uv. Run these commands from the repository root. The test suite also needs OpenGL/EGL and the DejaVu fonts for rendering.

```bash
unset PYTHONPATH
uv sync --frozen
.venv/bin/python -m lab.reliability evidence/snapshot
.venv/bin/python -m unittest discover -s tests -q
```

The audit recomputes scores from the recorded states. It does not launch a new simulation.

### 2. Run fresh PhysX trials

Use an NVIDIA GPU and a separate Isaac Lab environment. The recorded setup used Isaac Sim 5.1, Python 3.11 and an RTX 4090 Laptop GPU. Set `ISAAC_PYTHON` to the Python executable in that environment if it differs from the default below.

```bash
export ISAAC_PYTHON="$HOME/env_isaaclab/bin/python"
ENVS=24 ./evaluate.sh
ENVS=1536 SEED=6025 ./evaluate.sh
```

Each run writes a new directory under `build/`. The small run checks installation. Only the full run matches the published sample size. GPU simulation can vary between runs. VS Code's default build task runs the full evaluation.

### 3. Train a new candidate

```bash
./population.sh build/experiment-01 6100 models/population/round-5.json clean
```

Use a fresh output directory for each experiment. The [population search](../lab/population.py) gives side 2 at −15° three times the training replicas while keeping evaluation balanced. The [continuous trainer](../lab/continuous.py) starts from [round 47](../evidence/anticipation/round-47.json) on a fresh checkout. It runs until interrupted or until two consecutive checks meet the statistical stopping criterion. Round 47 is a continuation checkpoint, separate from the table above.

[Development rounds 7–10](../docs/TRAINING.md) include subsequent candidate comparisons and selected profiles. These checkpoints are provided for analysis and do not replace the frozen benchmark.

## How the controller works

1. A frozen ONNX policy commands the stand-up maneuver. The base is free after reset.
2. The [PPO landing actor](../lab/landing_ppo.py) maps a 47-value touchdown state to ten bounded corrections. The [plantar clock](../lab/contact.py) adjusts gait phase from the two foot loads.
3. [Four profiles](../lab/curriculum.py) specialize the transfer and stride for each starting side and slope sign. Physics runs at 200 Hz and control at 50 Hz.

The [RTX gym demonstration](../evidence/free-highlights.mp4) uses a separate navigation controller. The archived [training notes](../docs/POPULATION.md) and [RTX setup](../docs/RTX.md) are in Spanish. Historical clips may show earlier assisted controllers.

## Project mirrors

[Personal GitHub](https://github.com/david2526IA/microduck-isaac-lab-locomotion-fall-recovery) · [Bravo Robots](https://github.com/Bravo-Robots/microduck-isaac-lab-locomotion-fall-recovery)

## Reuse and attribution

The [Apache 2.0 license](../LICENSE) covers project code. Robot meshes carry CC BY-NC-SA 4.0 terms. Third-party policies, textures and character assets have separate provenance. Read [THIRD_PARTY.md](../THIRD_PARTY.md) before redistribution. This is a simulation research project.

## Model export and contributions

Run `.venv/bin/python huggingface/inference.py` for a standalone CPU example. The [release guide](../CONTRIBUTING.md) explains how to verify the Safetensors export, rebuild the GIF and package the model for Hugging Face.
