"""Equipment stations around the robot's clear training lane (metres)."""

from pxr import Gf
from pxr import UsdGeom as U
from pxr import UsdPhysics as P


def dress(stage, bind, ball):
    steel = (0.20, 0.24, 0.28)
    navy = (0.012, 0.03, 0.055)
    lemon = (0.88, 0.94, 0.045)
    coral = (0.95, 0.105, 0.018)
    blue = (0.026, 0.22, 0.46)

    def box(name, xyz, size, color, solid=False):
        o = U.Cube.Define(stage, "/Practice/" + name)
        o.CreateSizeAttr(2)
        o.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        o.AddScaleOp().Set(Gf.Vec3f(*size))
        bind(o, color, 0.48)
        if solid:
            P.CollisionAPI.Apply(o.GetPrim())
        return o

    def tube(name, p, q, r, color):
        curve = U.BasisCurves.Define(stage, "/Practice/" + name)
        curve.CreateTypeAttr("linear")
        curve.CreateCurveVertexCountsAttr([2])
        curve.CreatePointsAttr([p, q])
        curve.CreateWidthsAttr([2 * r])
        curve.SetWidthsInterpolation("constant")
        bind(curve, color, 0.32)

    # Two mobile two-tier ball racks, each with a tubular frame and four casters.
    for j, (x, y) in enumerate([(3.95, -2.14), (6.2, 1.92)]):
        for k, s in enumerate((-1, 1)):
            for end, r in enumerate((-1, 1)):
                u, v = x + s * 0.162, y + r * 0.59
                tube(f"Post{j}_{k}_{end}", (u, v, 0.07), (u, v, 0.89), 0.016, steel)
                wheel = U.Cylinder.Define(stage, f"/Practice/Wheel{j}_{k}_{end}")
                wheel.CreateAxisAttr("X")
                wheel.CreateHeightAttr(0.041)
                wheel.CreateRadiusAttr(0.048)
                wheel.AddTranslateOp().Set((u, v, 0.05))
                bind(wheel, navy)
            for level, z in enumerate([0.17, 0.54]):
                tube(
                    f"Shelf{j}_{k}_{level}",
                    (x + s * 0.084, y - 0.59, z),
                    (x + s * 0.084, y + 0.59, z),
                    0.015,
                    steel,
                )
                tube(
                    f"Cross{j}_{k}_{level}",
                    (x - 0.17, y + s * 0.59, z),
                    (x + 0.17, y + s * 0.59, z),
                    0.015,
                    steel,
                )
            tube(
                f"Handle{j}_{k}",
                (x - 0.17, y + s * 0.59, 0.89),
                (x + 0.17, y + s * 0.59, 0.89),
                0.019,
                navy,
            )
        for level, z in enumerate([0.274, 0.644]):
            for k in range(4 if not level else 3):
                ball(f"Stored{j}_{level}_{k}", (x, y - 0.405 + k * 0.27, z), False)
    # Flat speed ladder and paired hurdles form a separate conditioning lane.
    for j, y in enumerate([-3.22, -2.7]):
        box(f"Strap{j}", (2.2, y, 0.003), (2.15, 0.016, 0.003), navy)
    for i in range(11):
        box(f"Rung{i}", (0.1 + i * 0.42, -2.96, 0.008), (0.021, 0.28, 0.005), lemon)
    for i in range(5):
        x = 4.68 + i * 0.80
        for j, s in enumerate((-1, 1)):
            y = -0.84 + s * 0.33
            tube(f"Leg{i}_{j}", (x - 0.14, y, 0.016), (x, y, 0.25), 0.018, coral)
            tube(
                f"Foot{i}_{j}", (x - 0.14, y, 0.016), (x + 0.16, y, 0.016), 0.017, navy
            )
        tube(f"Bar{i}", (x, -1.17, 0.25), (x, -0.51, 0.25), 0.019, lemon)
    for i in range(3):
        for j in range(3):
            box(
                f"Mat{i}_{j}",
                (5.33 + i * 0.76, 3.54, 0.034 + j * 0.067),
                (0.36, 0.86, 0.032),
                blue if j % 2 == 0 else navy,
            )
    # Markers at the entrance, edge of the slalom and finish. Keep the two
    # crossing lanes unobstructed and the spectator camera outside the props.
    marks = [
        (0.34, -0.81),
        (0.40, 0.98),
        (1.54, -1.18),
        (1.65, 1.03),
        (2.91, 0.86),
        (3.97, 0.64),
        (3.98, -0.65),
    ]
    marks += [(4.6 + 0.8 * j, 0.63 + 0.48 * (j % 2)) for j in range(6)]
    for i, (x, y) in enumerate(marks):
        box(f"Base{i}", (x, y, 0.013), (0.108, 0.108, 0.013), navy, True)
        cone = U.Cone.Define(stage, f"/Practice/Cone{i}")
        cone.CreateRadiusAttr(0.098)
        cone.CreateHeightAttr(0.286)
        cone.AddTranslateOp().Set((x, y, 0.165))
        bind(cone, lemon, 0.49)
        P.CollisionAPI.Apply(cone.GetPrim())
        for j, z in enumerate([0.105, 0.161]):
            band = U.Cylinder.Define(stage, f"/Practice/Band{i}_{j}")
            band.CreateRadiusAttr(0.098 * (0.308 - z) / 0.286 + 0.004)
            band.CreateHeightAttr(0.016)
            band.AddTranslateOp().Set((x, y, z))
            bind(band, (0.93, 0.95, 0.9))
    # Finish target and rubber floor markers are below the camera height filter.
    for i, (x, y) in enumerate([(3.65, 0), (0.05, -0.36), (0.05, 0.36)]):
        target = U.Cylinder.Define(stage, f"/Practice/Spot{i}")
        target.CreateHeightAttr(0.002)
        target.CreateRadiusAttr(0.167 if not i else 0.073)
        target.AddTranslateOp().Set((x, y, 0.003))
        bind(target, (0.01, 0.36, 0.29) if not i else lemon)
    for i, y in enumerate([-1.66, 1.72]):
        for j in range(9):
            box(
                f"Dash{i}_{j}",
                (0.16 + j * 0.49, y, 0.002),
                (0.115, 0.014, 0.001),
                (0.93, 0.88, 0.72),
            )
