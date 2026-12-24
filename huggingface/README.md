---
language: en
license: apache-2.0
tags:
- robotics
- reinforcement-learning
- isaac-lab
- microduck
- pytorch
---
# MicroDuck · Residual landing controller for bipedal recovery

This CPU-ready PyTorch actor predicts ten bounded adjustments to a gait controller at touchdown. It is a component of a simulation experiment, not a stand-alone walking policy. The export contains the actor, normalization statistics and output scales. The critic, robot meshes and external stand-up policy are excluded.

## Run locally

Download the files in this folder together. With Python 3.12 and PyTorch installed, run the example from the model directory.

```bash
python -m pip install torch safetensors
python inference.py
```

The function `inference.predict(state)` accepts one vector or a batch of 47-value vectors. Use the same conventions as the PhysX training environment. The included sample is a recorded landing.

| Zero-based slice | Input |
|---|---|
| 0–2 | Root position relative to the environment origin, m |
| 3–6 | Root quaternion, xyzw |
| 7–12 | Root linear and angular velocities, m/s and rad/s |
| 13–26 | Fourteen joint positions in controller order, rad |
| 27–40 | Joint velocities in the same order, rad/s |
| 41–42 | Left and right normal loads, N |
| 43–45 | Body-frame angular velocity, rad/s |
| 46 | Signed cross-slope angle, rad |

The two tanh hidden layers have 64 and 32 units. Add outputs in order to gait parameter indices `[1, 2, 3, 5, 9, 10, 11, 12, 14, 15]`. These are parameter corrections, not joint targets.

## Training and evaluation

PPO learns from simulated landings. An archived mix of successful and failed outcomes initializes the value baseline. The exported actor matched the original CPU outputs exactly on 1,535 recorded touchdown states. One of the 1,536 benchmark episodes lacked a recorded touchdown.

The **full round 5 system**, including the frozen stand-up controller and side-specific gait parameters, passed 659 of 1,536 seven-second trials on seed 6025. Side 2 at −15° passed 24 of 384. Zero trials met the strict slip limit. These counts do not measure the isolated actor. The model assumes a known incline. No hardware deployment or independent simulator transfer is validated.

## Source and license

[Personal GitHub](https://github.com/david2526IA/microduck-isaac-lab-locomotion-fall-recovery) · [Bravo Robots](https://github.com/Bravo-Robots/microduck-isaac-lab-locomotion-fall-recovery)

The original model export and inference example are released under Apache 2.0. Simulator assets and third-party gait policies are excluded.
