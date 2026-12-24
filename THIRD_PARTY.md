# Sources, licences and provenance

World model code and adapted control module: Apache-2.0.

- Robot MJCF and STL meshes: [Pollen MicroDuck RL](https://github.com/pollen-robotics/microduck_rl).
  Meshes retain [CC BY-NC-SA 4.0](third_party/robot/LICENSE-MODELS.md); the robot code's
  [Apache licence](third_party/robot/LICENSE) is also retained.
- `alpha_stand.onnx` and `velstand.onnx`: [official Pollen policies](https://huggingface.co/pollen-robotics/microduck-policies).
- `progresion_4_mejor.onnx`: previous local workshop training using the official
  `Mjlab-Velocity-Flat-MicroDuck` task, checkpoint 1499. It is **not an official
  Pollen checkpoint** and was not trained by this project.
- `third_party/infer_policy.py`: unchanged Apache-2.0 workshop adaptation of Pollen
  inference. All copied files have SHA-256 entries in `third_party/manifest.json`.
- Control module derived from the local MicroDuck Goalkeeper release fb25763, in turn adapted from
  [Bravo Robots' indoor search project](https://github.com/Bravo-Robots/microduck-indoor-object-search-rl), Apache-2.0.
- BAM M6 actuator model: [Rhoban BAM](https://github.com/Rhoban/bam), Apache-2.0,
  pinned commit in `pyproject.toml` and `uv.lock`.
- [MuJoCo](https://github.com/google-deepmind/mujoco) supplies rigid-body simulation.

The predictor ranks commands. The gait is unchanged. Model files retain their original terms.

## PhysX pedestrians

The clothed adult athletes, texture maps, idle poses and walking cycles in
[native/people](native/people) are adapted from [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox/tree/0943055db6ec570bcef9f2c8b41c9e5467c808f9/Assets).
Copyright (c) 2020 Microsoft. Included under the [MIT license](native/people/LICENSE.md).
The original files are Sports_Female_02 and Sports_Male_04 under Avatars/Professions,
their f013 and m026 color maps, and the f/m walk_slow_01 and idle_breathe_01 animations.
The assets are skinned and sampled by Blender. The runtime interpolates cached vertices,
computes smooth normals and synchronizes foot placement with travel distance.
The native PhysX stage uses a sampled joint cycle with assisted balance and translation.

## Court wood

[White Maple Veneer](https://polyhaven.com/a/white_maple_veneer) by Jenelle van Heerden, [Poly Haven CC0](https://polyhaven.com/license). The original 2K diffuse texture is stored in `native/materials/maple.jpg`. The plank atlas is generated locally by `native/maple.py`.
