"""Independent PhysX episodes on flat and inclined ground, without the RTX viewer."""

# ruff: noqa: E402
import json
import os
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

app = SimulationApp(
    {"headless": True, "limit_cpu_threads": 2},
    experience=os.environ["EXP_PATH"] + "/isaacsim.exp.base.zero_delay.kit",
)
import carb.settings
import omni.physics.tensors as tensors
from balance import SupportPlane
from physical import (
    Balance,
    Gf,
    P,
    PhysicsSchemaTools,
    U,
    UsdUtils,
    build,
    get_physx_interface,
    get_physx_simulation_interface,
    shape,
    tread,
)
from pxr import Usd
from stride import Stride

carb.settings.get_settings().set("/physics/updateToUsd", False)
rig = np.load("build/rtx/rig.npz")
phys = get_physx_interface()
sim = get_physx_simulation_interface()
phys.set_thread_count(1)


def check(angle, strength, case="flat", value=0, policy=None):
    stage = Usd.Stage.CreateInMemory()
    U.SetStageMetersPerUnit(stage, 1.0)
    U.SetStageUpAxis(stage, U.Tokens.z)
    build(stage, rig)
    contacts = {}
    steps = []
    lifts = []
    peak_lift = np.zeros(2)
    touching = set()
    support = SupportPlane()
    inclined = case in ("ramp", "uphill", "rest", "downhill")
    if inclined:
        ground = U.Cube(stage.GetPrimAtPath("/Ground"))
        if os.getenv("DUCK_TREAD"):
            tread(stage, ground.GetPrim())
        translate, scale = ground.GetOrderedXformOps()
        translate.Set(Gf.Vec3d(0, 0, -0.05 / np.cos(np.radians(value))))
        rotate = ground.AddRotateXOp()
        rotate.Set(float(value))
        ground.SetXformOpOrder([translate, rotate, scale])
        # Align the initial feet with the slope, avoiding a spawn penetration.
        slope = Gf.Rotation(Gf.Vec3d(1, 0, 0), float(value))
        if case in ("uphill", "downhill"):
            slope = (
                Gf.Rotation(Gf.Vec3d(0, 0, 1), 90 if case == "uphill" else -90) * slope
            )
        lift = Gf.Vec3d(0, 0, 0)
        if case == "rest":
            # Start prone/supine with the lowest collider 2 mm above the plane.
            pitch = Gf.Rotation(Gf.Vec3d(0, 1, 0), float(angle))
            low = min(
                pitch.TransformDir(Gf.Vec3d(*rig["x"][j]))[2] - 0.051 for j in (1, 10)
            )
            for j in (6, 15):
                center, half = rig[f"foot{j}"]
                low = min(
                    low,
                    pitch.TransformDir(Gf.Vec3d(*(rig["x"][j] + center)))[2] - half[0],
                )
            lift = slope.TransformDir(Gf.Vec3d(0, 0, 0.002 - low))
            slope = pitch * slope
        for j in range(1, 16):
            pos, orient = U.Xform(
                stage.GetPrimAtPath(f"/Duck/B{j}")
            ).GetOrderedXformOps()
            pos.Set(slope.TransformDir(pos.Get()) + lift)
            orient.Set(Gf.Quatf(slope.GetQuat()))
    elif case == "wall":
        shape(
            stage,
            "/Wall",
            [0, (value + 0.03) * (1 if angle == 90 else -1), 0.3],
            [2, 0.03, 0.3],
        )
    elif case == "balls":
        for k, side in enumerate((1, -1)):
            ball = U.Sphere.Define(stage, f"/Hit{k}")
            ball.CreateRadiusAttr(0.12)
            ball.AddTranslateOp().Set((0.18, side * (0.95 + k * 0.45), 0.121))
            P.CollisionAPI.Apply(ball.GetPrim())
            rb = P.RigidBodyAPI.Apply(ball.GetPrim())
            rb.CreateVelocityAttr((0, 0, 0))
            rb.CreateAngularVelocityAttr((0, 0, 0))
            P.MassAPI.Apply(ball.GetPrim()).CreateMassAttr(0.62)
    cache = UsdUtils.StageCache.Get()
    sid = cache.Insert(stage).ToLongInt()
    assert sim.attach_stage(sid)
    try:

        def record(headers, data):
            for h in headers:
                names = [
                    str(PhysicsSchemaTools.intToSdfPath(a))
                    for a in (h.actor0, h.actor1)
                ]
                if any(n.startswith("/Duck/") for n in names):
                    if "/Ground" in names and h.num_contact_data:
                        touching.update(
                            n for n in names if n in ("/Duck/B6", "/Duck/B15")
                        )
                    if "/Wall" in names:
                        support.wall = 600
                    if inclined and "/Ground" in names and h.num_contact_data:
                        contact = data[h.contact_data_offset]
                        support.update(contact.position, contact.normal)
                    for n in names:
                        if n.startswith(("/Wall", "/Hit", "/Ground")):
                            contacts.setdefault(n, i * 0.005)

        i = 0
        subscription = sim.subscribe_contact_report_events(record)
        sim.simulate(0.005, 0)
        sim.fetch_results()
        sv = tensors.create_simulation_view("numpy", sid)
        art = sv.create_articulation_view("/Duck/B1")
        order = np.array([int(n[1:]) - 2 for n in art.shared_metatype.dof_names])
        idx = np.array([0], np.int32)
        gait = Stride(rig["cycle"])
        bal = Balance(rig["home"], order)
        if policy is not None:
            bal.policy = policy
            bal.search = True
        early_m = 0.0
        rise = None
        fall = None
        start = None
        peak_retry = 0
        lowest = 1
        finish = 5400
        returns = 0
        upright = 0
        second_fall = None
        for i in range(5400):
            if case == "balls" and i == 160:
                for k, side in enumerate((1, -1)):
                    rb = P.RigidBodyAPI(stage.GetPrimAtPath(f"/Hit{k}"))
                    rb.GetVelocityAttr().Set((0, -side * value, 0))
                    rb.GetAngularVelocityAttr().Set(
                        (float(np.degrees(side * value / 0.12)), 0, 0)
                    )
            if i == 300 and case not in ("balls", "rest"):
                h = phys.get_rigidbody_transformation("/Duck/B10")["position"]
                a = np.radians(angle)
                sim.apply_force_at_pos(
                    sid,
                    PhysicsSchemaTools.sdfPathToInt("/Duck/B10"),
                    carb.Float3(
                        float(strength * np.cos(a)), float(strength * np.sin(a)), 0
                    ),
                    carb.Float3(*h),
                    "Impulse",
                )
            if i % 4 == 0:
                q = bal.step(
                    art,
                    gait.step(0.22 if i >= 100 and bal.state == "MARCHA" else 0, 0),
                    support,
                )

                art.set_dof_position_targets(q[order].astype("f")[None], idx)
                root = art.get_root_transforms()[0]
                if os.getenv("DUCK_TRACE") and i % 40 == 0:
                    print(
                        "POSE",
                        i * 0.005,
                        bal.state,
                        np.round(root[:3], 3),
                        round(support.clearance(root[:3]), 3),
                        round(1 - 2 * (root[3] ** 2 + root[4] ** 2), 3),
                        bal.stable,
                        flush=True,
                    )
                peak_retry = max(peak_retry, bal.retries)
                if rise is not None and i - rise == 240:
                    early_m = float(np.linalg.norm(root[:2] - start))
                if bal.falls and fall is None:
                    fall = i
                if bal.falls == 2 and second_fall is None:
                    second_fall = i
                    if os.getenv("DUCK_TRAIN") in (
                        "stance",
                        "follow",
                        "walk",
                        "timing",
                    ):
                        break
                if stress and bal.falls > bal.rises:
                    finish = 5400
                if bal.rises > returns:
                    returns = bal.rises
                    rise = i
                    start = root[:2].copy()
                    steps.clear()
                    lifts.clear()
                    peak_lift.fill(0)
                    heading = np.array(
                        [
                            1 - 2 * (root[4] ** 2 + root[5] ** 2),
                            2 * (root[3] * root[4] + root[5] * root[6]),
                        ]
                    )
                    finish = i + int(os.getenv("DUCK_WALK_TICKS", "240"))
                if (
                    fall is not None
                    and i > fall + 70
                    and support.clearance(root[:3]) > 0.1
                    and 1 - 2 * (root[3] ** 2 + root[4] ** 2) > 0.93
                ):
                    upright += 1
                lowest = min(lowest, 1 - 2 * (root[3] ** 2 + root[4] ** 2))
                if (
                    (policy is not None and i >= 2400)
                    or i >= finish
                    or (inclined and abs(root[1]) > 2.0)
                    or bal.state == "SIN APOYO"
                    or (not bal.falls and i >= 1100)
                ):
                    break
            if rise is not None and i % 4 == 0 and inclined:
                # Lowest vertex of each oriented collision box, not the ankle origin.
                from scipy.spatial.transform import Rotation

                clearances = []
                for foot_id in (6, 15):
                    pose = phys.get_rigidbody_transformation(f"/Duck/B{foot_id}")
                    axis = (
                        Rotation.from_quat(list(pose["rotation"])).as_matrix().T
                        @ support.normal
                    )
                    center, half = rig[f"foot{foot_id}"]
                    clearances.append(
                        support.clearance(list(pose["position"]))
                        + axis @ center
                        - abs(axis) @ half
                    )
                peak_lift = np.maximum(peak_lift, clearances)
                if max(clearances) > 0.002 and min(clearances) < 0.0015:
                    raised = int(np.argmax(clearances))
                    if not lifts or lifts[-1] != raised:
                        lifts.append(raised)
            if rise is not None and len(touching) == 1:
                foot = next(iter(touching))
                if not steps or steps[-1] != foot:
                    steps.append(foot)
            touching.clear()
            sim.simulate(0.005, (i + 1) * 0.005)
            sim.fetch_results()
        displacement = 0 if start is None else float(np.linalg.norm(root[:2] - start))
        recovered = bool(
            rise
            and i >= finish
            and bal.falls == bal.rises
            and not (inclined and abs(root[1]) > 2.0)
            and bal.state == "MARCHA"
            and support.clearance(root[:3]) > 0.1
            and displacement > 0.06
        )
        return dict(
            early_m=early_m,
            alternating_lifts=max(0, len(lifts) - 1),
            peak_lift_mm=(peak_lift * 1000).tolist(),
            rise_context=bal.gait_context,
            support_changes=max(0, len(steps) - 1),
            forward_m=float((root[:2] - start) @ heading) if start is not None else 0.0,
            tread=bool(inclined and os.getenv("DUCK_TREAD")),
            upright_s=upright * 0.02,
            adapter=bal.active_adapter,
            held_s=(i - rise) * 0.005 if rise is not None else 0.0,
            end_y=float(root[1]),
            end_x=float(root[0]),
            left_surface=bool(inclined and abs(root[1]) > 2.0),
            falls_before_push=bool(
                case not in ("balls", "rest") and fall is not None and fall < 300
            ),
            final_clearance_m=support.clearance(root[:3]),
            case=case,
            parameter=value,
            contacts_s=contacts,
            first_fall_s=None if fall is None else fall * 0.005,
            angle=angle,
            impulse_ns=strength,
            peak_deg=float(np.degrees(np.arccos(np.clip(lowest, -1, 1)))),
            falls=bal.falls,
            rises=bal.rises,
            retries=peak_retry,
            duration_s=(rise - fall) * 0.005 if rise else None,
            after_m=displacement,
            result="recovered"
            if recovered
            else "resisted"
            if not bal.falls
            else "failed",
        )
    finally:
        del subscription
        sim.detach_stage()
        cache.Erase(stage)


stress = os.getenv("DUCK_STRESS") == "1"
out = Path(
    os.getenv(
        "DUCK_REPORT",
        "build/rtx/stress.json" if stress else "build/rtx/directions.json",
    )
)
rows = []
cases = (
    (
        [(a, 0.36, "ramp", s) for s in (3, 6, 10, 15, 15.47) for a in (90, 270)]
        + [(a, 0.36, "wall", d) for d in (0.14, 0.21, 0.28) for a in (90, 270)]
        + [(0, 0, "balls", v) for v in (1.0, 1.3, 1.6, 2.0, 2.4)]
    )
    if stress
    else [(a, f) for f in (0.22, 0.36) for a in range(0, 360, 15)]
)
try:
    if os.getenv("DUCK_LONG") or os.getenv("DUCK_TRAIN") in ("walk", "timing"):
        os.environ.setdefault("DUCK_WALK_TICKS", "600")
    if os.getenv("DUCK_AUDIT"):
        cases = [
            (angle, f, kind, deg)
            for deg in (10, 15)
            for kind in ("ramp", "uphill")
            for f in (0.22, 0.36)
            for angle in (90, 270)
        ]
        cases += [(angle, 0.36, "wall", d) for d in (0.21, 0.28) for angle in (90, 270)]
        cases += [(angle, 0.31, "wall", 0.24) for angle in (90, 270)]
    if os.getenv("DUCK_LONG"):
        cases = [(a, 0.36, "ramp", d) for d in (10, 15) for a in (90, 270)]
    if os.getenv("DUCK_TRACE"):
        cases = [
            (90, 0.22, "ramp", 15),
            (90, 0.36, "downhill", 15),
            (270, 0.36, "downhill", 15),
        ]
    if os.getenv("DUCK_REST"):
        cases = [(angle, 0, "rest", deg) for deg in (10, 15) for angle in (90, 270)]
    if os.getenv("DUCK_TRAIN"):
        from adapt import train

        if os.getenv("DUCK_TRAIN") in ("brake", "refine"):
            from adapt import brake as train

        if os.getenv("DUCK_TRAIN") == "climb":
            from adapt import climb as train
        if os.getenv("DUCK_TRAIN") == "resume":
            from adapt import resume as train
        if os.getenv("DUCK_TRAIN") in ("stance", "follow"):
            from adapt import stance as train
        if os.getenv("DUCK_TRAIN") == "walk":
            from slope import train
        if os.getenv("DUCK_TRAIN") == "timing":
            from slope import timing as train
        train(check)
        cases = []
    if os.getenv("DUCK_PAIR"):
        if not os.getenv("DUCK_AUDIT"):
            raise ValueError("DUCK_PAIR requires DUCK_AUDIT")
        os.environ["DUCK_WALK_TICKS"] = "600"
        long_rows = [check(a, 0.36, "ramp", d) for d in (10, 15) for a in (90, 270)]
        out.with_name(out.stem + "-long.json").write_text(
            json.dumps(long_rows, indent=2) + "\n"
        )
        os.environ["DUCK_WALK_TICKS"] = "240"
    for case in cases:
        rows.append(check(*case))
        print("TRIAL", rows[-1], flush=True)
        out.write_text(json.dumps(rows, indent=2) + "\n")
finally:
    app.close()
