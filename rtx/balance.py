"""Transfer Pollen alpha_stand to the free PhysX articulation at 50 Hz."""

from pathlib import Path

import numpy as np

# Same actuator order and neutral angles as third_party/infer_policy.py.
HOME = np.array(
    [
        0,
        -0.0873,
        -0.4579,
        -0.0049,
        0.453,
        0.3491,
        0.3491,
        0,
        0,
        0,
        0.0873,
        0.4579,
        0.0049,
        -0.453,
    ]
)
LOW = np.array(
    [
        -0.436,
        -0.384,
        -1.57,
        -1.57,
        -1.57,
        -1.57,
        -1.57,
        -2.967,
        -0.436,
        -0.524,
        -0.384,
        -1.57,
        -1.57,
        -1.57,
    ]
)
HIGH = np.array(
    [
        0.524,
        0.384,
        1.57,
        1.57,
        1.57,
        1.047,
        1.57,
        2.967,
        0.436,
        0.436,
        0.384,
        1.57,
        1.57,
        1.57,
    ]
)


def load():
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(
            Path(__file__).resolve().parents[1]
            / "third_party/policies/alpha_stand.onnx"
        ),
        opts,
        providers=["CPUExecutionProvider"],
    )


class Balance:
    def __init__(self, home, order):
        from importlib import import_module

        self.adapter = (
            import_module(".adapt", __package__)
            if __package__
            else import_module("adapt")
        )
        self.policy = self.adapter.parameters()
        self.gait_context = None
        self.transfer = 0
        self.climb_ticks = 0
        self.cross_slope = None
        self.home = home
        self.inv = np.argsort(order)
        self.net = load()
        self.retries = 0
        self.direction = 0.0
        self.gain = 0.30
        self.last = np.zeros(14)
        self.target = np.zeros(14)
        self.state = "MARCHA"
        self.falls = self.rises = self.age = self.stable = self.calls = 0

    def step(self, art, reference, support=None):
        from scipy.spatial.transform import Rotation

        root = art.get_root_transforms()[0]
        height = root[2] if support is None else support.clearance(root[:3])
        rot = Rotation.from_quat(root[3:]).as_matrix()
        up = rot[2, 2]
        key = self.adapter.context(support)
        if key not in ("incline", "steep"):
            self.cross_slope = None
            self.gait_context = None
        elif self.cross_slope is None:
            # Latch approach heading before tumbling. Along the grade the
            # original controller did better than the cross-slope residual.
            tangent = rot[:2, 0]
            downhill = support.normal[:2]
            self.cross_slope = abs(tangent @ downhill) < 0.5 * np.linalg.norm(downhill)
        if (
            key in ("incline", "steep")
            and not self.cross_slope
            and not getattr(self, "search", False)
        ):
            key = None
        if support is not None and support.wall:
            support.wall -= 1
        # Select a recovery branch from measured velocity, never the impulse label.
        if key == "incline" and "climb" in self.policy:
            ascent = -(
                support.normal[:2] @ art.get_root_velocities()[0, :2]
            ) / np.linalg.norm(support.normal[:2])
            if ascent > 0.22 and self.state == "MARCHA":
                self.climb_ticks = 100
            if self.climb_ticks:
                key = "climb"
                if self.state == "MARCHA":
                    self.climb_ticks -= 1
        else:
            self.climb_ticks = 0
        self.active_adapter = key if key in self.policy else None
        w = self.policy.get(key)
        if key == "steep" and self.rises and "resume" in self.policy:
            w = self.policy["resume"]
        if (
            key == "steep"
            and self.rises
            and self.state == "MARCHA"
            and "stance" in self.policy
        ):
            # Adjust sagittal and lateral loading independently after the rise.
            phase = (
                "follow"
                if self.transfer >= 16 and "follow" in self.policy
                else "stance"
            )
            self.transfer += 1
            stride, roll, pitch, ankle, neck, spread = self.policy[phase]
            reference = reference * stride
            reference[[1, 10]] += [roll + spread, roll - spread]
            reference[[2, 11]] += [pitch, -pitch]
            reference[[4, 13]] += [ankle, -ankle]
            reference[8] += neck
            w = None
        gravity = rot[2]
        if w is not None:
            local = rot.T @ support.normal
            gravity = gravity + w[0] * (local - gravity)
            reference = reference * w[2]
            reference[[1, 10]] += w[1] * (rot[2, 1] - local[1])
            reference[[2, 11]] += [
                w[1] * (rot[2, 0] - local[0]),
                -w[1] * (rot[2, 0] - local[0]),
            ]
        gyro = rot.T @ art.get_root_velocities()[0, 3:]
        if (
            self.state == "MARCHA"
            and self.gait_context is not None
            and key in ("steep", "incline", "climb")
        ):
            gait = self.policy.get("walk15" if key == "steep" else "walk10")
            if self.gait_context == "climb" and key in ("climb", "incline"):
                gait = self.policy.get("walk_climb", gait)
            if isinstance(gait, dict):
                # Smooth first steps before switching to the endurance gait.
                self.transfer += 1
                gait = gait["weights"] if self.transfer > gait["start"] else None
            if gait is not None:
                # Residual around the loaded gait, with damping in body axes.
                stride, lateral, pitch, ankle, spread, damping = gait[:6]
                if len(gait) == 7:
                    # Opposed pitch axes: split knee flexion across hip and ankle
                    # to shorten the swing leg while keeping its sole parallel.
                    swing = np.clip(-reference[3] / 0.12, 0.0, 1.0)
                    reference[[2, 3, 4]] -= gait[6] * swing * np.array([0.5, 1.0, 0.5])
                if len(gait) == 8:
                    # Shift weight cyclically in sync with knee and hip swing.
                    lateral += gait[6] * reference[3] + gait[7] * reference[2]
                if len(gait) == 9:
                    # Couple flexion to the swing phase of the uphill leg.
                    knee, hip, foot = gait[6:]
                    swing = np.clip(-reference[3] / 0.15, 0.0, 1.0)
                    reference[[2, 3, 4]] += swing * np.array([hip, knee, foot])
                reference *= stride
                bank = lateral - damping * gyro[0]
                reference[[1, 10]] += [bank + spread, bank - spread]
                reference[[2, 11]] += [pitch, -pitch]
                reference[[4, 13]] += [ankle, -ankle]
        if self.state == "MARCHA" and (up < 0.82 or height < 0.085):
            self.state = "CAÍDA"
            # Pitch sign comes from projected gravity, never the test impulse.
            self.gain = 0.20 if rot[2, 0] > 0 else 0.30
            self.retries = 0
            self.direction = float(np.degrees(np.arctan2(-rot[2, 1], -rot[2, 0])) % 360)
            self.falls += 1
            self.age = self.stable = 0
            self.last.fill(0)
            self.target.fill(0)
        if self.state != "MARCHA":
            self.age += 1
            # A side roll can trap the policy in a repeated rocking cycle.
            # Release the old command, fold to neutral, then retry from the
            # measured orientation without changing any rigid-body pose.
            if self.age >= 350 and self.stable == 0 and self.retries < 2:
                self.retries += 1
                self.age = 1
                self.state = "REINTENTO"
                self.last.fill(0)
                self.target.fill(0)
                self.gain = (
                    (0.25 if self.retries == 1 else 0.36)
                    if abs(rot[2, 1]) > 0.55
                    else (0.20 if rot[2, 0] > 0 else 0.30)
                )
            if self.age > 450:
                self.state = "SIN APOYO"
                return np.zeros(14)
            if self.age < (round(w[6]) if w is not None and len(w) > 6 else 24):
                return np.zeros(14)
            self.state = "LEVANTARSE"
        # Suppress the standing policy during nominal swing. It takes over
        # on loss of balance and contributes a bounded correction before that.
        if self.state == "MARCHA" and up > 0.992:
            self.last.fill(0)
            self.target.fill(0)
            return reference
        q = art.get_dof_positions()[0, self.inv] + self.home - HOME
        v = art.get_dof_velocities()[0, self.inv]
        obs = np.r_[gyro, -gravity, q, v, self.last, np.zeros(13)].astype("f")
        self.last = self.net.run(None, {"obs": obs[None]})[0][0]
        if w is not None:
            self.last = self.last.copy()
            self.last[[1, 10]] += w[3]
            self.last[[2, 11]] += [w[4], -w[4]]
        self.calls += 1
        desired = np.clip(self.last + HOME, LOW, HIGH) - self.home
        # Learn when to brake the large stand-up swing. Keep the original
        # stability thresholds and never command the free base.
        if w is not None and len(w) > 7 and self.state != "MARCHA" and height > 0.085:
            alignment = float(support.normal @ rot[:, 2])
            blend = np.clip((alignment - w[7]) / 0.15, 0.0, 1.0)
            desired = desired * (1 - blend) + reference * blend
        gain = self.gain if w is None else self.gain * w[5]
        self.target = (1 - gain) * self.target + gain * desired
        if self.state == "MARCHA":
            return reference + np.clip((0.992 - up) * 3, 0, 0.45) * np.clip(
                self.target, -0.22, 0.22
            )
        # On steep inclines the feet can be stable while the torso follows the slope.
        aligned = up
        if support is not None and 0.94 < support.normal[2] < 0.99 and up > 0.94:
            aligned = max(up, float(support.normal @ rot[:, 2]))
        stable = aligned > 0.985 and height > 0.103 and np.linalg.norm(gyro) < 2
        # Abandon the handoff if balance is lost again during the blend.
        if self.stable >= 10 and (up < 0.92 or height < 0.095):
            self.stable = 0
        self.stable = self.stable + 1 if stable or self.stable >= 10 else 0
        if self.stable >= 10:
            self.state = "ESTABILIZAR"
            if self.stable >= 42 and aligned > 0.985 and height > 0.105:
                self.state = "MARCHA"
                self.transfer = 0
                self.gait_context = key
                self.rises += 1
                self.gain = 0.30
            return self.target * max(0, (30 - self.stable) / 20)
        return self.target


class SupportPlane:
    """Last load-bearing plane from PhysX contacts. Reject vertical faces."""

    def __init__(self):
        self.wall = 0
        self.normal = np.array([0.0, 0.0, 1.0])
        self.offset = 0.0

    def update(self, point, normal):
        n = np.asarray(normal, dtype=float)
        if abs(n[2]) < 0.90:
            return
        self.normal = n if n[2] > 0 else -n
        self.offset = float(self.normal @ np.asarray(point))

    def clearance(self, position):
        return float(self.normal @ position - self.offset)
