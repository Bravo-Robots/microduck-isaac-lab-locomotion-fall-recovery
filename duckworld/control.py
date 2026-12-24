"""BAM M6 and original ONNX motor inference; never sets root poses during play.

Adapter derived from Bravo Robots' indoor search project (Apache-2.0).
"""

import contextlib
import importlib.util
import io
import math
import os
from pathlib import Path

import mujoco
import numpy as np

from .scene import POLICIES, ROOT

FOV = math.pi / 2


def upstream():
    path = ROOT / "third_party/infer_policy.py"
    if not path.exists():
        raise FileNotFoundError(f"Official inference adapter missing: {path}")
    spec = importlib.util.spec_from_file_location("microduck_official_inference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def robot(scene_path):
    up = upstream()
    with contextlib.redirect_stdout(io.StringIO()):
        bm = up.load_bam_model(200.0, 7.4, None)
        model, data, bam, _ = up.load_mujoco_with_bam(
            str(scene_path), bm, 0.005, 0.1, 6.0
        )
        gait = Path(
            os.environ.get(
                "MICRODUCK_WALK_POLICY", POLICIES / "progresion_4_mejor.onnx"
            )
        )
        policy = up.PolicyInference(
            model,
            data,
            walking_onnx_path=str(gait),
            standing_onnx_path=str(POLICIES / "alpha_stand.onnx"),
            bam_ctrl=bam,
            use_projected_gravity=True,
            new_cmd_obs=True,
        )
        mujoco.mj_resetDataKeyframe(
            model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
        )
        data.qpos[2] = 0.125
        bam.reset(data.qpos)
        policy.set_position_targets(policy.default_pose)
        mujoco.mj_forward(model, data)
    # Match 90 degree horizontal sensing model for 4:3 camera images.
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
    model.cam_fovy[camera] = math.degrees(2 * math.atan(math.tan(FOV / 2) * 240 / 320))
    # The upstream display camera points into the head in this checkout.
    # Calibrate its optical axes at HOME: +x robot forward, image right=-y,
    # image up=+z. Keep the mount on the articulated head thereafter.
    yaw = yaw_of(data)
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    up_axis = np.array([0.0, 0.0, 1.0])
    desired = np.column_stack([right, up_axis, -forward])
    body = int(model.cam_bodyid[camera])
    local = data.xmat[body].reshape(3, 3).T @ desired
    mujoco.mju_mat2Quat(model.cam_quat[camera], local.flatten())
    mujoco.mj_forward(model, data)
    return model, data, bam, policy


def command(policy, vx=0.0, vy=0.0, yaw=0.0):
    policy.vel_cmd = np.array([vx, vy, yaw], dtype=np.float32)
    # Suppress upstream's per-command logs; no control code is changed.
    with contextlib.redirect_stdout(io.StringIO()):
        policy._update_policy_session()
        policy._update_command()


def tick(model, data, bam, policy, on_physics_step=None):
    action = policy.infer()
    policy.apply_action(action)
    for _ in range(4):
        bam.update()
        mujoco.mj_step(model, data)
        if on_physics_step is not None:
            on_physics_step(data)


def yaw_of(data):
    w, x, y, z = data.qpos[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
