"""Dynamic or scripted rolling basketball and solid training equipment."""

import os

import numpy as np
from pxr import UsdGeom as U
from pxr import UsdPhysics as P


def populate(stage, bind, pose, shape, case):
    free = os.getenv("DUCK_FREE") == "1"
    obj = U.Cube.Define(stage, "/Box")
    obj.CreateSizeAttr(2)
    obj.AddTranslateOp().Set((1.87, 0.16, 0.135))
    obj.AddScaleOp().Set((0.157, 0.155, 0.135))
    P.CollisionAPI.Apply(obj.GetPrim())
    bind(obj, (0.024, 0.142, 0.47), 0.56)
    for i, z in enumerate([0.027, 0.239]):
        tape = U.Cube.Define(stage, f"/Tape{i}")
        tape.CreateSizeAttr(2)
        tape.AddTranslateOp().Set((1.87, 0.16, z))
        tape.AddScaleOp().Set((0.158, 0.156, 0.009))
        bind(tape, (0.83, 0.87, 0.91))
    # Convex wedge with its own sloping collision surface.
    ramp = U.Mesh.Define(stage, "/Ramp")
    ramp.CreatePointsAttr(
        [
            (x, y, z)
            for y in (-0.46, -0.06)
            for x, z in [(2.63, 0), (3.19, 0), (3.19, 0.155)]
        ]
    )
    ramp.CreateFaceVertexCountsAttr([3, 3, 4, 4, 4])
    ramp.CreateFaceVertexIndicesAttr(
        [0, 1, 2, 5, 4, 3, 0, 3, 4, 1, 1, 4, 5, 2, 2, 5, 3, 0]
    )
    ramp.CreateSubdivisionSchemeAttr("none")
    ramp.CreateDoubleSidedAttr(True)
    bind(ramp, (0.024, 0.36, 0.25), 0.59)
    P.CollisionAPI.Apply(ramp.GetPrim())
    P.MeshCollisionAPI.Apply(ramp.GetPrim()).CreateApproximationAttr("convexHull")
    for j in range(10):
        x = 2.673 + j * 0.052
        rib = U.Cube.Define(stage, f"/Rib{j}")
        rib.CreateSizeAttr(2)
        rib.AddTranslateOp().Set((x, -0.26, (x - 2.63) * 0.155 / 0.56 + 0.001))
        rib.AddRotateYOp().Set(-15.47)
        rib.AddScaleOp().Set((0.006, 0.196, 0.0015))
        bind(rib, (0.015, 0.082, 0.065) if j not in (0, 9) else (0.98, 0.66, 0.05))

    def basketball(name, position, moving):
        root = U.Xform.Define(stage, "/" + name)
        op = root.AddTranslateOp()
        spin = root.AddRotateXOp()
        if moving:
            rb = P.RigidBodyAPI.Apply(root.GetPrim())
            rb.CreateKinematicEnabledAttr(not free)
            if free:
                from pxr import PhysxSchema as X

                P.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.62)
                X.PhysxRigidBodyAPI.Apply(root.GetPrim()).CreateAngularDampingAttr(0.08)
                rb.CreateVelocityAttr((0, 0, 0))
                rb.CreateAngularVelocityAttr((0, 0, 0))
        ball = U.Sphere.Define(stage, f"/{name}/Skin")
        ball.CreateRadiusAttr(0.12)
        bind(ball, (0.78, 0.112, 0.018), 0.65)
        if moving:
            P.CollisionAPI.Apply(ball.GetPrim())
        for i in range(4):
            curve = U.BasisCurves.Define(stage, f"/{name}/Seam{i}")
            curve.CreateTypeAttr("linear")
            curve.CreateCurveVertexCountsAttr([97])
            t = np.linspace(0, 2 * np.pi, 97)
            phi = (
                np.zeros_like(t)
                if i == 0
                else np.full_like(t, np.pi / 2)
                if i == 1
                else (1 if i == 2 else -1) * (0.46 + 0.22 * np.cos(2 * t))
            )
            pts = (
                np.c_[np.cos(t) * np.cos(phi), np.sin(t), np.cos(t) * np.sin(phi)]
                * 0.1202
            )
            curve.CreatePointsAttr(pts.tolist())
            curve.CreateWidthsAttr([0.005])
            curve.SetWidthsInterpolation("constant")
            bind(curve, (0.013, 0.009, 0.006))

        op.Set(position)
        return op, spin

    from training import dress

    dress(stage, bind, basketball)
    if free:
        from launches import sample
        from pxr import UsdShade

        mat = UsdShade.Material.Define(stage, "/Looks/RubberBall")
        rubber = P.MaterialAPI.Apply(mat.GetPrim())
        rubber.CreateStaticFrictionAttr(0.65)
        rubber.CreateDynamicFrictionAttr(0.52)
        rubber.CreateRestitutionAttr(0.78)
        pending = []
        for i, (x, delay, vx, vy) in enumerate(sample(int(os.environ["DUCK_SEED"]))):
            name = f"Pass{i}"
            basketball(name, (x, float(-np.sign(vy) * 1.68), 0.121), True)
            prim = stage.GetPrimAtPath("/" + name)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
            pending.append((delay, P.RigidBodyAPI(prim), vx, vy))

        def release(t, visual=True):
            if not visual:
                while pending and t >= pending[0][0]:
                    _, rb, vx, vy = pending.pop(0)
                    rb.GetVelocityAttr().Set((vx, vy, 0))
                    rb.GetAngularVelocityAttr().Set(
                        (float(np.degrees(-vy / 0.12)), float(np.degrees(vx / 0.12)), 0)
                    )

        return release
    # Kinematic transverse passes at three independent points of the route.
    passes = [(1.04, 4.9, 0.26), (2.34, 16.3, -0.34), (3.60, 26.8, 0.39)]
    balls = [
        basketball(f"Pass{i}", (x, 0.0, 0.12), True)
        for i, (x, _, _) in enumerate(passes)
    ]

    def move(t, visual=True):
        for (x, cross, v), (op, spin) in zip(passes, balls):
            y = float(np.clip((t - cross) * v, -1.92, 1.96))
            op.Set((x, y, 0.12))
            spin.Set(float(-np.degrees(y / 0.12)))

    move(0)
    return move
