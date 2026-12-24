"""Textured Rocketbox athletes with distance-driven walking cycles."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Vt
from pxr import UsdGeom as U
from pxr import UsdPhysics as P
from pxr import UsdShade as S


def populate(stage, bind, pose, shape, case):
    def solid(path, kind, center, dims, color):
        obj = kind.Define(stage, path)
        if kind == U.Cube:
            obj.CreateSizeAttr(2)
        else:
            obj.CreateRadiusAttr(1)
        obj.AddTranslateOp().Set(Gf.Vec3d(*center))
        obj.AddScaleOp().Set(Gf.Vec3f(*dims))
        bind(obj, color, 0.55)
        return obj

    # Distinct geometry, with conservative physical envelopes for people.
    for i, (x, y, z, half) in enumerate(
        [(1.73, 0.18, 0.15, (0.165, 0.15, 0.15)), (2.94, -0.18, 0.115, (0.115,) * 3)]
    ):
        name = "/Equipment%d" % i
        obj = solid(
            name,
            U.Cube if i == 0 else U.Sphere,
            (x, y, z),
            half,
            (0.04, 0.23, 0.72) if i == 0 else (0.9, 0.16, 0.012),
        )
        P.CollisionAPI.Apply(obj.GetPrim())
        if not i:
            for j, h in enumerate((0.036, 0.265)):
                solid(
                    "/Stripe%d" % j,
                    U.Cube,
                    (x, y, h),
                    (0.166, 0.151, 0.009),
                    (0.9, 0.95, 1.0),
                )
        else:
            for k in range(3):
                seam = U.BasisCurves.Define(stage, f"/Seam{k}")
                seam.CreateTypeAttr("linear")
                seam.CreateCurveVertexCountsAttr([49])
                seam.CreatePointsAttr(
                    [
                        np.array([x, y, z])
                        + np.roll([0.115 * np.cos(t), 0.115 * np.sin(t), 0], k)
                        for t in np.linspace(0, 2 * np.pi, 49)
                    ]
                )
                seam.CreateWidthsAttr([0.005])
                seam.SetWidthsInterpolation("constant")
                bind(seam, (0.016, 0.009, 0.006))
    people = [Athlete(stage, i, shape) for i in range(2)]

    def move(t, visual=True):
        for i, person in enumerate(people):
            blocked = case == "blocked" and i == 0
            clock = t - (4.1 if i == 0 else 13.0)
            if blocked:
                clock = min(t - 3.8, 0) + max(0, t - 7.5)
            distance = float(np.clip(clock * 0.49, -1.31, 1.31))
            person.op.Set(
                (
                    (0.93 if blocked else 1.02) if i == 0 else 2.55,
                    (1 - 2 * i) * distance,
                    0.0,
                )
            )
            if visual:
                blend = min(1.0, (1.31 - abs(distance)) / 0.18)
                if blocked:
                    blend *= min(1.0, abs(distance) / 0.17)
                person.set_pose(distance, blend)

    move(0.0)
    return move


ASSETS = Path("native/people").resolve()


def texture(stage, name, mesh):
    path = "/Looks/" + name
    mat = S.Material.Define(stage, path)
    sh = S.Shader.Define(stage, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.67)
    uv = S.Shader.Define(stage, path + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = S.Shader.Define(stage, path + "/Albedo")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(ASSETS / (name + ".png")))
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv.ConnectableAPI(), "result"
    )
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    if "opacity" in name:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
            tex.ConnectableAPI(), "a"
        )
        sh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.35)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    S.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


class Athlete:
    def __init__(self, stage, i, shape):
        name = "/Walker%d" % i
        root = U.Xform.Define(stage, name)
        self.op = root.AddTranslateOp()
        root.AddOrientOp().Set(Gf.Quatf(1) if i else Gf.Quatf(0, 0, 0, 1))
        P.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)
        shape(stage, name + "/Envelope", [0, 0, 0.84], [0.23, 0.235, 0.84])
        a = np.load(ASSETS / f"athlete{i}.npz")
        self.frames = a["frames"]
        self.still = a["still"]
        # Infer travel from shoe vertices that remain planted across samples.
        # This avoids driving the swing and stance phases at a uniform rate.
        steps = []
        for p, q in zip(self.frames, np.roll(self.frames, -1, axis=0)):
            planted = (p[:, 2] < 0.022) & (q[:, 2] < 0.022)
            steps.append(float(np.median(q[planted, 1] - p[planted, 1])))
        self.travel = np.r_[0.0, np.cumsum(steps)]
        assert np.all(np.diff(self.travel) > 0)
        self.stride = self.travel[-1]
        self.parts = []
        for j, label in enumerate(a["names"]):
            mask = a["mats"] == j
            ids, faces = np.unique(a["faces"][mask].flatten(), return_inverse=True)
            mesh = U.Mesh.Define(stage, name + "/" + label)
            mesh.CreateFaceVertexCountsAttr([3] * int(mask.sum()))
            mesh.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(faces.flatten().astype("i"))
            )
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDoubleSidedAttr(True)
            uv = U.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
            )
            uv.Set(Vt.Vec2fArray.FromNumpy(a["uv"][mask].reshape(-1, 2).copy()))
            texture(stage, str(label), mesh)
            mesh.SetNormalsInterpolation("vertex")
            self.parts.append(
                (
                    mesh.CreatePointsAttr(),
                    mesh.CreateNormalsAttr(),
                    ids,
                    faces.reshape(-1, 3),
                )
            )
        self.last = None

    def set_pose(self, distance, blend):
        if self.last == (distance, blend):
            return
        self.last = distance, blend
        phase = np.interp(
            distance % self.stride, self.travel, np.arange(len(self.travel))
        ) % len(self.frames)
        j = int(phase)
        frac = phase - j
        walk = (1 - frac) * self.frames[j] + frac * self.frames[
            (j + 1) % len(self.frames)
        ]
        points = blend * walk + (1 - blend) * self.still
        points[:, 2] -= points[:, 2].min()
        for attr, normals, idx, faces in self.parts:
            pos = points[idx].astype("f")
            tri = pos[faces]
            area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            smooth = np.zeros_like(pos)
            for column in faces.T:
                np.add.at(smooth, column, area)
            smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-10)
            normals.Set(Vt.Vec3fArray.FromNumpy(smooth))
            attr.Set(Vt.Vec3fArray.FromNumpy(pos))
