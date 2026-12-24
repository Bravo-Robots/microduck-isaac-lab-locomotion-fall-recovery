"""Full-size indoor training hall. All dimensions in metres."""

import numpy as np
from pxr import Sdf
from pxr import UsdGeom as U
from pxr import UsdLux as L


def build(stage, cube, bind):
    teal = (0.012, 0.115, 0.145)
    navy = (0.012, 0.031, 0.047)
    metal = (0.16, 0.19, 0.22)
    white = (0.91, 0.92, 0.89)
    orange = (0.85, 0.115, 0.012)
    floor = U.Mesh.Define(stage, "/Gym/Maple")
    points = []
    uv = []
    for i in range(5):
        for j in range(3):
            x = -14 + i * 6.4
            y = -9.5 + j * 19 / 3
            points.extend(
                [
                    (x, y, 0),
                    (x + 6.4, y, 0),
                    (x + 6.4, y + 19 / 3, 0),
                    (x, y + 19 / 3, 0),
                ]
            )
            uv.extend([(0, 0), (1, 0), (1, 1), (0, 1)])
    floor.CreatePointsAttr(points)
    floor.CreateFaceVertexCountsAttr([4] * 15)
    floor.CreateFaceVertexIndicesAttr(list(range(60)))
    floor.CreateSubdivisionSchemeAttr("none")
    U.PrimvarsAPI(floor).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    ).Set(uv)
    bind(floor, (0.7, 0.48, 0.29), 0.35, wood=True)

    def line(name, pts, width, col):
        crv = U.BasisCurves.Define(stage, "/Gym/" + name)
        crv.CreateTypeAttr("linear")
        crv.CreateCurveVertexCountsAttr([len(pts)])
        crv.CreatePointsAttr(pts)
        crv.CreateWidthsAttr([width])
        crv.SetWidthsInterpolation("constant")
        bind(crv, col)

    def arc(name, x, r, t0, t1, z=0.001):
        ts = np.linspace(t0, t1, 181)
        pts = [
            (x + rr * np.cos(t), rr * np.sin(t), z)
            for t in ts
            for rr in (r - 0.025, r + 0.025)
        ]
        m = U.Mesh.Define(stage, "/Gym/" + name)
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexCountsAttr([4] * 180)
        m.CreateFaceVertexIndicesAttr(
            [j + k for j in range(0, 360, 2) for k in (0, 1, 3, 2)]
        )
        m.CreateDoubleSidedAttr(True)
        m.CreateSubdivisionSchemeAttr("none")
        bind(m, white)

    arc("Centre", 2, 1.8, 0, 2 * np.pi)
    cube("CentreLine", (2, 0, 0.0005), (0.025, 7.53, 0.0004), white)
    for k, s in enumerate((-1, 1)):
        end = 2 + s * 14
        cube(f"End{k}", (end, 0, 0.0004), (0.025, 7.53, 0.0003), white)
        cube(f"Side{k}", (2, s * 7.5, 0.0004), (14, 0.025, 0.0003), white)
        cube(f"Key{k}", (end - s * 2.9, 0, 0.00025), (2.9, 2.45, 0.0002), teal)
        arc(f"Free{k}", end - s * 5.8, 1.8, 0, 2 * np.pi)
        arc(
            f"Three{k}",
            end - s * 1.575,
            6.75,
            (-1.36 if s < 0 else np.pi - 1.36),
            (1.36 if s < 0 else np.pi + 1.36),
        )
        for j, y in enumerate((-1, 1)):
            cube(
                f"Lane{k}_{j}",
                (end - s * 2.9, 2.45 * y, 0.001),
                (2.9, 0.025, 0.0005),
                white,
            )
            cube(
                f"Corner{k}_{j}",
                (end - s * 1.49, 6.6 * y, 0.001),
                (1.49, 0.025, 0.0005),
                white,
            )
        cube(f"FreeLine{k}", (end - s * 5.8, 0, 0.001), (0.025, 2.45, 0.0005), white)
        cube(f"Wall{k}", (2 + 16.3 * s, 0, 4.7), (0.1, 13, 4.7), (0.35, 0.29, 0.21))
        for j in range(30):
            cube(
                f"Pad{k}_{j}",
                (2 + 16.11 * s, -11.6 + 0.8 * j, 1),
                (0.085, 0.394, 1),
                teal if j % 6 else navy,
            )
            cube(
                f"Slat{k}_{j}",
                (2 + 16.16 * s, -11.6 + 0.8 * j, 5.55),
                (0.045, 0.022, 3.54),
                metal,
            )
        x = end - 1.575 * s
        cube(f"Stand{k}", (end + 1.2 * s, 0, 1.67), (0.19, 0.35, 1.67), navy)
        cube(f"Arm{k}", (end, 0, 3.34), (1.2, 0.11, 0.08), metal)
        cube(f"Board{k}", (x + 0.375 * s, 0, 3.475), (0.032, 0.90, 0.525), white)
        cube(
            f"Back{k}",
            (x + 0.34 * s, 0, 3.475),
            (0.004, 0.84, 0.465),
            (0.26, 0.41, 0.46),
        )
        for side in (-1, 1):
            cube(
                f"Paint{k}_{side + 1}",
                (x + 0.33 * s, 0.29 * side, 3.28),
                (0.005, 0.022, 0.225),
                white,
            )
            cube(
                f"PaintB{k}_{side + 1}",
                (x + 0.33 * s, 0, 3.28 + 0.206 * side),
                (0.005, 0.30, 0.02),
                white,
            )
        line(
            f"Rim{k}",
            [
                (x + 0.225 * np.cos(t), 0.225 * np.sin(t), 3.041)
                for t in np.linspace(0, 2 * np.pi, 73)
            ],
            0.018,
            orange,
        )
        for j in range(24):
            line(
                f"Net{k}_{j}",
                [
                    (
                        x + (0.225 - 0.09 * h) * np.cos(t),
                        (0.225 - 0.09 * h) * np.sin(t),
                        3.04 - 0.43 * h,
                    )
                    for h in np.linspace(0, 1, 9)
                    for t in [j * np.pi / 12 + (-1) ** j * h * 0.91]
                ],
                0.005,
                white,
            )
        # Grandstands start outside the two-metre run-off.
        for j in range(4):
            y = (9.93 + 0.78 * j) * s
            cube(
                f"Step{k}_{j}", (2, y, 0.19 * (j + 1)), (16, 0.39, 0.19 * (j + 1)), navy
            )
            for i in range(58):
                if i % 12 in (0, 1):
                    continue
                xx = -13.36 + 0.54 * i
                clr = teal if (i + j * 3) % 17 else orange
                cube(
                    f"Seat{k}_{j}_{i}",
                    (xx, y, 0.38 * (j + 1) + 0.048),
                    (0.241, 0.226, 0.048),
                    clr,
                )
                cube(
                    f"Rest{k}_{j}_{i}",
                    (xx, y + s * 0.21, 0.38 * (j + 1) + 0.28),
                    (0.232, 0.033, 0.20),
                    clr,
                )
                cube(
                    f"Grip{k}_{j}_{i}",
                    (xx, y + s * 0.174, 0.38 * (j + 1) + 0.42),
                    (0.064, 0.006, 0.014),
                    navy,
                )
        for i in range(5):
            x = -13.1 + i * 6.48
            line(
                f"Rail{k}_{i}",
                [
                    (x, s * 9.63, 0.37),
                    (x, s * 9.63, 1.27),
                    (x, s * 12.44, 2.52),
                    (x, s * 12.44, 1.49),
                ],
                0.05,
                (0.55, 0.59, 0.63),
            )
            for j in range(8):
                cube(
                    f"Nosing{k}_{i}_{j}",
                    (x, s * (9.55 + j * 0.39), 0.19 * (j + 1)),
                    (0.48, 0.025, 0.009),
                    (0.85, 0.65, 0.24),
                )
        pane = cube(
            f"Glass{k}", (2, 15 * s, 5.4), (24, 0.05, 6), (0.62, 0.78, 0.96), glow=1.6
        )
        U.PrimvarsAPI(pane).CreatePrimvar(
            "doNotCastShadows", Sdf.ValueTypeNames.Bool, "constant"
        ).Set(True)
        for i in range(19):
            cube(
                f"Frame{k}_{i}", (-14 + i * 1.8, 13 * s, 5), (0.066, 0.095, 4.6), metal
            )
        for j in range(4):
            cube(f"Beam{k}_{j}", (2, 13 * s, 2.1 + j * 1.95), (16.4, 0.09, 0.05), metal)
    cube("Roof", (2, 0, 9.5), (16.4, 13.3, 0.12), (0.54, 0.56, 0.58))
    for j in range(11):
        x = -13 + j * 3
        cube(f"Girder{j}", (x, 0, 8.94), (0.09, 13, 0.24), metal)
        for i in range(5):
            cube(
                f"LED{j}_{i}",
                (x, i * 4.5 - 9, 8.63),
                (0.14, 1.35, 0.035),
                white,
                glow=8,
            )
    sun = L.DistantLight.Define(stage, "/Sun")
    sun.CreateIntensityAttr(3900)
    sun.CreateAngleAttr(2.4)
    sun.CreateColorAttr((1.0, 0.86, 0.68))
    sun.AddRotateXYZOp().Set((-67, 8, -17))
    L.DomeLight.Define(stage, "/Ambient").CreateIntensityAttr(310)
    for i in range(3):
        light = L.RectLight.Define(stage, f"/Bank{i}")
        light.AddTranslateOp().Set((2 + (i - 1) * 9, 0, 8.49))
        light.CreateWidthAttr(6.5)
        light.CreateHeightAttr(11.0)
        light.CreateIntensityAttr(1470)
        light.CreateColorAttr((0.93, 0.96, 1.0))
