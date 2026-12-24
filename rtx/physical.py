"""Native PhysX articulation with selectable free or assisted base."""

import json
import os
from multiprocessing.connection import Listener

import numpy as np
from omni.physx import get_physx_interface, get_physx_simulation_interface
from pxr import (
    Gf,
    PhysicsSchemaTools,
    UsdUtils,
)
from pxr import (
    PhysxSchema as X,
)
from pxr import (
    UsdGeom as U,
)
from pxr import (
    UsdPhysics as P,
)
from scipy.spatial.transform import Rotation

FREE = os.getenv("DUCK_FREE") == "1"


BALANCE = FREE and os.getenv("DUCK_BALANCE") == "1"
if BALANCE:
    import sys

    sys.path.insert(0, os.path.abspath("build/rtx/ort"))
    from balance import HIGH, LOW, Balance


def vec(x):
    return Gf.Vec3f(*map(float, x))


def body(i):
    return "/Duck/B%d" % i


def shape(stage, path, xyz, half):
    o = U.Cube.Define(stage, path)
    o.CreateSizeAttr(2)
    o.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
    o.AddScaleOp().Set(vec(half))
    o.CreateVisibilityAttr("invisible")
    P.CollisionAPI.Apply(o.GetPrim())
    cp = X.PhysxCollisionAPI.Apply(o.GetPrim())
    cp.CreateContactOffsetAttr(0.0015)
    cp.CreateRestOffsetAttr(0.0)
    return o


def tread(stage, prim):
    """Explicit dry, high-traction test surface. Only used on opted-in ramps."""
    from pxr import UsdShade

    m = UsdShade.Material.Define(stage, "/Looks/Tread")
    material = P.MaterialAPI.Apply(m.GetPrim())
    material.CreateStaticFrictionAttr(0.95)
    material.CreateDynamicFrictionAttr(0.8)
    material.CreateRestitutionAttr(0.0)
    X.PhysxMaterialAPI.Apply(m.GetPrim()).CreateFrictionCombineModeAttr("max")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(m, materialPurpose="physics")


def drive(j, name, k, d, f):
    motor = P.DriveAPI.Apply(j.GetPrim(), name)
    motor.CreateTypeAttr("force")
    motor.CreateStiffnessAttr(k)
    motor.CreateDampingAttr(d)
    motor.CreateMaxForceAttr(f)
    motor.CreateTargetVelocityAttr(0)
    motor.CreateTargetPositionAttr(0)
    return motor


def build(stage, rig):
    scene = P.Scene.Define(stage, "/Physics")
    scene.CreateGravityDirectionAttr().Set((0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    X.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(
        200 if FREE else 50
    )
    if FREE:
        scene_api = X.PhysxSceneAPI.Apply(scene.GetPrim())
        scene_api.CreateEnableGPUDynamicsAttr(False)
        scene_api.CreateBroadphaseTypeAttr("MBP")
        # Front risers stop long rolls before the edge of the floor.
        for i, side in enumerate((-1, 1)):
            shape(stage, f"/Riser{i}", [2, side * 9.93, 0.19], [16, 0.39, 0.19])
    shape(stage, "/Ground", [2, 0, -0.05], [16, 9.5, 0.05])
    x = rig["x"]
    motors = []
    for i in range(1, 16):
        obj = U.Xform.Define(stage, body(i))
        obj.AddTranslateOp().Set(Gf.Vec3d(*x[i]))
        obj.AddOrientOp().Set(Gf.Quatf(1))
        prim = obj.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        mass = P.MassAPI.Apply(prim)
        mass.CreateMassAttr(float(rig["mass"][i]))
        mass.CreateDiagonalInertiaAttr(vec(np.ones(3) * rig["mass"][i] * 0.0017))
        mass.CreateCenterOfMassAttr((0, 0, 0))
        X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
        if i in (6, 15):
            shape(stage, body(i) + "/Foot", *rig[f"foot{i}"])
        if i in (1, 10):
            shape(stage, body(i) + "/Shell", [0, 0, 0], [0.051, 0.045, 0.032])
        if i == 1:
            P.ArticulationRootAPI.Apply(prim)
            X.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)
            continue
        parent = rig["parent"][i]
        j = P.RevoluteJoint.Define(stage, "/Joints/J%d" % i)
        j.CreateBody0Rel().SetTargets([body(parent)])
        j.CreateBody1Rel().SetTargets([body(i)])
        anchor = rig["anchor"][i - 1]
        j.CreateLocalPos0Attr(vec(anchor - x[parent]))
        j.CreateLocalPos1Attr(vec(anchor - x[i]))
        rot = Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*rig["axis"][i - 1])).GetQuat()
        j.CreateLocalRot0Attr(Gf.Quatf(rot))
        j.CreateLocalRot1Attr(Gf.Quatf(rot))
        j.CreateAxisAttr("X")
        if BALANCE:
            j.CreateLowerLimitAttr(float(np.degrees(LOW[i - 2] - rig["home"][i - 2])))
            j.CreateUpperLimitAttr(float(np.degrees(HIGH[i - 2] - rig["home"][i - 2])))
        motors.append(drive(j, "angular", 0.14, 0.004, 1.3).GetTargetPositionAttr())
    if FREE:
        return motors, []
    # D6 support keeps roll and pitch upright. Feet bear the vertical load.
    j = P.Joint.Define(stage, "/Support")
    j.CreateBody1Rel().SetTargets([body(1)])
    j.CreateExcludeFromArticulationAttr(True)
    for axis in ["rotX", "rotY"]:
        limit = P.LimitAPI.Apply(j.GetPrim(), axis)
        limit.CreateLowAttr(1)
        limit.CreateHighAttr(-1)
    support = [
        drive(j, k, 0, 65, 16).GetTargetVelocityAttr() for k in ["transX", "transY"]
    ]
    support.append(drive(j, "rotZ", 0, 0.015, 1.2).GetTargetVelocityAttr())
    return motors, support


def serve(
    stage,
    app,
    base,
    a,
    rig,
    bind,
    pose,
    eye,
    outside,
    rgb,
    depth,
    view,
    params=None,
):
    motors, support = build(stage, rig)
    from pxr import Sdf

    course = os.getenv("COURSE", "standard")
    objects = course == "objects"
    if objects:
        from course_objects import populate
    else:
        from walkers import populate
    import cv2
    from PIL import Image

    move = populate(stage, bind, pose, shape, os.getenv("COURSE", "standard"))
    if BALANCE and objects and os.getenv("DUCK_TREAD"):
        tread(stage, stage.GetPrimAtPath("/Ramp"))
    worker = os.getenv("DUCK_WORKER") == "1"
    streamed = bool(os.getenv("DUCK_DYNAMICS")) and not worker
    if not worker:
        for _ in range(8):
            app.update()
        import omni.replicator.core as rep

        if BALANCE:
            import carb.settings

            carb.settings.get_settings().set_int("/omni/replicator/RTSubframes", 1)
        rep.orchestrator.step(rt_subframes=1 if BALANCE else 2, delta_time=0.0)
        # Finish Replicator initialization before allowing in-flight renders.
        if streamed and BALANCE and params is not None:
            carb.settings.get_settings().set_bool("/app/hydraEngine/waitIdle", False)
        if streamed:
            import omni.timeline

            carb.settings.get_settings().set_bool("/app/player/playSimulations", False)
            omni.timeline.get_timeline_interface().play()
        if os.getenv("INSPECT_PEOPLE"):
            from inspect_people import inspect

            inspect(app, move, outside, view)
    sim = get_physx_simulation_interface()
    phys = get_physx_interface()
    # One small articulation fits on a single simulation worker.
    phys.set_thread_count(1)
    sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    import time

    import carb.settings

    carb.settings.get_settings().set("/physics/updateToUsd", False)
    if not streamed:
        assert sim.attach_stage(sid)
    start = time.perf_counter()

    def state(i):
        s = phys.get_rigidbody_transformation(body(i))
        return np.array(s["position"]), Rotation.from_quat(s["rotation"]).as_matrix()

    contacts = set()
    if BALANCE:
        from balance import SupportPlane

        terrain = SupportPlane()

    def report(headers, data):
        for h in headers:
            pair = tuple(
                str(PhysicsSchemaTools.intToSdfPath(k)) for k in [h.actor0, h.actor1]
            )
            contacts.add(pair)
            if BALANCE and any(name.startswith(("/Wall", "/Riser")) for name in pair):
                terrain.wall = 600
            if (
                BALANCE
                and h.num_contact_data
                and ("/Ground" in pair or "/Ramp" in pair)
            ):
                point = data[h.contact_data_offset]
                terrain.update(point.position, point.normal)

    # Keep the subscription alive until the last physical step.
    _subscription = sim.subscribe_contact_report_events(report)
    phase = 0

    if FREE and not streamed:
        import omni.physics.tensors as tensors
        from stride import Stride

        sim.simulate(0.005, 0)
        sim.fetch_results()
        sv = tensors.create_simulation_view("numpy", sid)
        art = sv.create_articulation_view("/Duck/B1")
        order = np.array([int(n[1:]) - 2 for n in art.shared_metatype.dof_names])
        idx = np.array([0], np.int32)
        frame_cs = 100 // int(os.environ["DUCK_HZ"])
        gait = Stride(rig["cycle"])
        if BALANCE:
            balance = Balance(rig["home"], order)
        assert not stage.GetPrimAtPath("/Support")

    fast = BALANCE and os.getenv("DUCK_SYNC") != "1"
    if BALANCE:
        impulse = float(os.getenv("DUCK_PUSH", "0"))
        angle = np.deg2rad(float(os.getenv("DUCK_ANGLE", "0")))
        if not np.isfinite(angle) or not abs(impulse) <= 1:
            raise ValueError("Invalid horizontal impulse")

    def advance(step, speed, rate):
        nonlocal phase
        if FREE:
            # 200 Hz integration, 50 Hz joint targets, 10 or 20 Hz RGB-D.
            for tick in (
                range(-100, 0) if step == 0 else range(2 * (step - frame_cs), 2 * step)
            ):
                if tick % 4 == 0:
                    move(tick * 0.005, False)
                    if BALANCE and tick == 200 and os.getenv("DUCK_PUSH"):
                        import carb

                        head = phys.get_rigidbody_transformation(body(10))["position"]
                        sim.apply_force_at_pos(
                            sid,
                            PhysicsSchemaTools.sdfPathToInt(body(10)),
                            carb.Float3(
                                float(impulse * np.cos(angle)),
                                float(impulse * np.sin(angle)),
                                0,
                            ),
                            carb.Float3(*head),
                            "Impulse",
                        )
                    q = (
                        gait.step(speed, rate)
                        if not BALANCE or balance.state == "MARCHA"
                        else gait.step(0, 0)
                    )
                    if BALANCE:
                        q = balance.step(art, q, terrain)
                    art.set_dof_position_targets(q[order].astype("f")[None], idx)
                sim.simulate(0.005, (tick + 101) * 0.005)
                sim.fetch_results()
            if not worker:
                phys.update_transformations(False, True, False)
            return state(1)
        for n in range(0, 20, 2):
            if n % 6 == 0:
                x, r = state(1) if step + n else (rig["x"][1], np.eye(3))
                with Sdf.ChangeBlock():
                    move(max(0, (step + n - 20) * 0.01), False)
                    for attr, v in zip(
                        support, [-speed * r[0, 0], -speed * r[1, 0], np.degrees(rate)]
                    ):
                        attr.Set(float(v))
                    goal = (
                        rig["cycle"][phase % len(rig["cycle"])]
                        if speed
                        else np.zeros(14)
                    )
                    for attr, v in zip(motors, goal):
                        attr.Set(float(np.degrees(v)))
                    phase += (1 if n == 18 else 3) * int(np.sign(speed))
            sim.simulate(0.02, (step + n) * 0.01)
            sim.fetch_results()
        phys.update_transformations(False, True, False)
        return state(1)

    if worker:
        from stream import produce

        frame_cs = 2

        def snapshot():
            actors = [phys.get_rigidbody_transformation(path) for path in paths]
            return dict(
                actors=[(list(a["position"]), list(a["rotation"])) for a in actors],
                contacts=list(contacts),
                adapter=balance.active_adapter,
                balance=balance.state,
                tilt_direction=balance.direction,
                retries=balance.retries,
                falls=balance.falls,
                rises=balance.rises,
                inferences=balance.calls,
            )

        paths = [body(i) for i in range(1, 16)] + [f"/Pass{i}" for i in range(3)]
        try:
            produce(advance, snapshot, contacts)
        finally:
            sim.detach_stage()
        return
    if streamed:
        from buffers import Frames
        from stream import connect

        frames = Frames(writer=True)
        dynamics = connect()
        transforms = []
        for path in [body(i) for i in range(1, 16)] + [f"/Pass{i}" for i in range(3)]:
            obj = U.Xformable(stage.GetPrimAtPath(path))
            obj.ClearXformOpOrder()
            transforms.append(obj.AddTransformOp())
        frame_cs = 0

    def image(ann):
        src = np.asarray(ann.get_data())
        if streamed and src.ndim == 3 and src.shape[2] == 4:
            return cv2.cvtColor(src, cv2.COLOR_RGBA2RGB)
        return src[..., :3].copy()

    def frame(step, speed, rate, sample=None):
        contacts.clear()
        t0 = time.perf_counter()
        if streamed:
            actors = sample.pop("actors")
            positions = np.array([p for p, q in actors])
            rotations = Rotation.from_quat([q for p, q in actors]).as_matrix()
            with Sdf.ChangeBlock():
                for op, x, rot in zip(transforms, positions, rotations):
                    pose(op, x, rot)
            pos, r = positions[0], rotations[0]
            hx, hr = positions[9], rotations[9]
        else:
            pos, r = advance(step, speed, rate)
            hx, hr = state(10)
        t1 = time.perf_counter()
        origin = hx + hr @ (a["eye"] - rig["x"][10])
        axes = hr @ a["axes"].reshape(3, 3)
        pose(eye, origin, axes)
        move(step * 0.01)
        target = pos + [0.54, 0, 0.73]
        loc = target + [-0.84, -2.57, 0.52]
        if objects:
            target = pos + [0.52, -0.065, 0.164]
            loc = target + [-1.63, 0.69, 0.32]
        mat = (
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*loc), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
        outside.Set(mat)
        t2 = time.perf_counter()
        if step == 0:
            # Accumulate at the real optical pose while physics remains frozen.
            for _ in range(24):
                app.update()
        app.update()
        extra = False
        if not fast:
            app.update()
        elif not streamed:
            # Never fuse a repeated depth buffer with the next head pose.
            probe = np.asarray(depth.get_data())[::13, ::13]
            if step and np.array_equal(probe, frame.last_depth):
                app.update()
                extra = True
                probe = np.asarray(depth.get_data())[::13, ::13]
            frame.last_depth = probe.copy()
        if step % 100 == 0:
            print(
                "PROFILE", extra, t1 - t0, t2 - t1, time.perf_counter() - t2, flush=True
            )
        info = dict(
            pos=pos.tolist(),
            yaw=float(np.arctan2(r[1, 0], r[0, 0])),
            origin=origin.tolist(),
            axes=axes.tolist(),
            contacts=list(contacts),
            feet=positions[[5, 14]].tolist()
            if streamed
            else [state(i)[0].tolist() for i in [6, 15]],
        )
        if streamed:
            info.update(
                **sample,
                free=True,
                up=float(r[2, 2]),
                balls=positions[-3:].tolist(),
                sim_time=step / 100,
                interval_cs=frame_cs,
            )
        elif FREE:
            info.update(
                free=True,
                up=float(r[2, 2]),
                balls=[
                    list(phys.get_rigidbody_transformation(f"/Pass{i}")["position"])
                    for i in range(3)
                ],
            )
        if BALANCE and not streamed:
            info.update(
                adapter=balance.active_adapter,
                balance=balance.state,
                tilt_direction=balance.direction,
                retries=balance.retries,
                falls=balance.falls,
                rises=balance.rises,
                inferences=balance.calls,
            )
        if params is not None:
            current = np.linalg.inv(
                np.asarray(params.get_data()["cameraViewTransform"]).reshape(4, 4)
            )
            history = getattr(frame, "history", [])
            history.append((info, mat, origin, axes))
            frame.history = history[-10:]
            errors = [
                np.linalg.norm(current[3, :3] - o)
                + np.linalg.norm(current[:3, :3].T - a)
                for _, _, o, a in history
            ]
            best = int(np.argmin(errors))
            info, mat, origin, axes = history[best]
            info = info.copy()
            info["pose_error"] = float(errors[best])
            info["lag"] = len(history) - 1 - best
            # A stale transform cannot produce a valid new observation.
            if info["sim_time"] <= delivered or info["pose_error"] >= 1e-5:
                return info, None
        head = image(rgb)
        scene = image(view)
        if not streamed and step in (0, 340):
            Image.fromarray(scene).save(base / f"{course}-{step}.png")
            Image.fromarray(head).save(base / f"{course}-eye-{step}.png")
        # Supersample the two RGB images. Keep range discontinuities sharp.
        small = cv2.resize(head, (320, 240), interpolation=cv2.INTER_AREA)
        z = np.asarray(depth.get_data(), dtype="f")[1::2, 1::2]
        if streamed:
            import zlib

            info["rgb_crc"] = zlib.crc32(scene.data)
            info["depth_crc"] = zlib.crc32(np.ascontiguousarray(z).data)
        if BALANCE:
            info["extra"] = extra
            info["timing_ms"] = [
                round(1000 * x, 2) for x in (t1 - t0, time.perf_counter() - t2)
            ]
            if os.getenv("DUCK_CHECK_DEPTH"):
                v, u = np.mgrid[160:235:4, 15:305:5]
                rays = np.stack(
                    [(u - 159.5) / 96, (119.5 - v) / 96, -np.ones_like(v)], 2
                )
                current = (origin[2], axes[2].copy())

                def residual(camera):
                    height, axis = camera
                    return float(np.median(np.abs(height + (rays @ axis) * z[v, u])))

                info["depth_check"] = [
                    residual(current),
                    residual(getattr(frame, "prev", current)),
                ]
                frame.prev = current
        color = scene
        info["objects"] = objects
        if streamed:
            return info, (mat, small, z, color)
        return info, np.array(mat).astype(
            "d"
        ).tobytes() + small.tobytes() + z.tobytes() + color.tobytes()

    with Listener(
        os.getenv("DUCK_SOCKET", "build/rtx/phys.sock"), family="AF_UNIX"
    ) as listener:
        print("NATIVE READY", flush=True)
        with listener.accept() as conn:
            from pacing import Pacer

            pacer = (
                Pacer()
                if not streamed and fast and os.getenv("DUCK_PACED") == "1"
                else None
            )
            step = 0
            delivered = -1
            previous_crc = None
            while True:
                try:
                    msg = json.loads(conn.recv_bytes())
                    if msg == "quit":
                        break
                    if pacer:
                        frame_cs = pacer.advance(time.perf_counter())
                        step += frame_cs
                    if streamed:
                        dynamics.send(msg)
                        for attempt in range(12):
                            now, sample = dynamics.recv()
                            frame_cs, step = now - step, now
                            info, raw = frame(step, *msg, sample)
                            # Publish only matched frames. Skipped renders must never
                            # overwrite the slot still being read by navigation.
                            if params is None or (
                                info["pose_error"] < 1e-5
                                and info["sim_time"] > delivered
                                and info["rgb_crc"] != previous_crc
                            ):
                                raw = frames.write(*raw)
                                break
                            if attempt == 11:
                                raise RuntimeError("No matching RTX frame")
                            dynamics.send(msg)
                        if params is not None:
                            info["contacts"] = list(
                                {
                                    tuple(pair)
                                    for state, *_ in frame.history
                                    if delivered < state["sim_time"] <= info["sim_time"]
                                    for pair in state["contacts"]
                                }
                            )
                            info["interval_cs"] = (
                                round(100 * (info["sim_time"] - delivered))
                                if delivered >= 0
                                else 0
                            )
                            delivered = info["sim_time"]
                            previous_crc = info["rgb_crc"]
                    else:
                        info, raw = frame(step, *msg)
                    if pacer:
                        info.update(sim_time=step / 100, interval_cs=frame_cs)
                    if step % 200 == 0:
                        print(
                            "STEP",
                            step,
                            time.perf_counter() - start,
                            info["pos"],
                            info["contacts"],
                            len(raw),
                            flush=True,
                        )
                    conn.send_bytes(json.dumps(info).encode())
                    conn.send_bytes(raw)
                    if not pacer and not streamed:
                        step += frame_cs if FREE else 20
                except (EOFError, BrokenPipeError, ConnectionResetError):
                    break
    if streamed:
        dynamics.send(None)
        dynamics.close()
    else:
        sim.detach_stage()
