"""Isaac Sim 5.1 RTX sensor service. Run via rtx.sh from the repository root."""

# ruff: noqa: E402
# Kit must load before its USD and Replicator modules.
import os

from isaacsim import SimulationApp

native = os.getenv("DUCK_PHYSX") == "1"
objects = native and os.getenv("COURSE") == "objects"
app = SimulationApp(
    dict(
        headless=True,
        limit_cpu_threads=4 if os.getenv("DUCK_BALANCE") else 32,
        renderer="RaytracedLighting",
        anti_aliasing=3 if native else 0,
        multi_gpu=False,
        width=960,
        height=540,
        disable_viewport_updates=True,
    ),
    experience=os.path.join(os.environ["EXP_PATH"], "isaacsim.exp.base.zero_delay.kit"),
)
import json
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Sdf, Vt
from pxr import UsdGeom as U
from pxr import UsdLux as L
from pxr import UsdShade as S

if native:
    import carb.settings

    carb.settings.get_settings().set_int("/rtx/post/dlss/execMode", 2)
base = Path("build/rtx").resolve()
stage = omni.usd.get_context().get_stage()
U.SetStageUpAxis(stage, U.Tokens.z)
U.SetStageMetersPerUnit(stage, 1.0)
a = np.load(base / "scene.npz")
print("READY KIT", flush=True)
materials = {}


def bind(obj, color, rough=0.42, metal=0.0, glow=0.0, wood=False):
    key = (*color, rough, metal, glow, wood)
    if key not in materials:
        path = "/Looks/M%d" % len(materials)
        mat = S.Material.Define(stage, path)
        sh = S.Shader.Define(stage, path + "/PBR")
        sh.CreateIdAttr("UsdPreviewSurface")

        def attr(name, val, kind=Sdf.ValueTypeNames.Float):
            i = sh.CreateInput(name, kind)
            i.Set(val)
            return i

        diffuse = attr(
            "diffuseColor", Gf.Vec3f(*map(float, color)), Sdf.ValueTypeNames.Color3f
        )
        attr("roughness", rough)
        attr("metallic", metal)
        if glow:
            attr("emissiveColor", Gf.Vec3f(*color) * glow, Sdf.ValueTypeNames.Color3f)
        if wood:
            uv = S.Shader.Define(stage, path + "/UV")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tex = S.Shader.Define(stage, path + "/Maple")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                str(base / ("boards.jpg" if native else "maple.png"))
            )
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv.ConnectableAPI(), "result"
            )
            diffuse.ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        materials[key] = mat
    S.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(materials[key])


def pose(op, pos, rotation=np.eye(3)):
    mat = np.eye(4)
    mat[:3, :3] = np.reshape(rotation, (3, 3)).T
    mat[3, :3] = pos
    op.Set(Gf.Matrix4d(*mat.flatten().tolist()))


def cube(name, xyz, size, color, **kwargs):
    obj = U.Cube.Define(stage, "/Gym/" + name)
    obj.CreateSizeAttr(2)
    obj.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    obj.AddScaleOp().Set(Gf.Vec3f(*size))
    bind(obj, color, **kwargs)
    return obj


if native:
    import hall

    hall.build(stage, cube, bind)
else:
    floor = U.Mesh.Define(stage, "/Gym/Maple")
    floor.CreatePointsAttr([(-1, -1.5, 0), (5, -1.5, 0), (5, 1.5, 0), (-1, 1.5, 0)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateSubdivisionSchemeAttr("none")
    U.PrimvarsAPI(floor).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    ).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    bind(floor, (0.6, 0.37, 0.18), 0.24, wood=True)
    cube("Apron", (2, 0, -0.035), (3.4, 3, 0.033), (0.015, 0.09, 0.11))
    for i, row in enumerate(a["boxes"]):
        name = row[0]
        v = list(map(float, row[1:]))
        if name.startswith(("panel", "wall")):
            continue
        if name.startswith("back"):
            # A moulded shell with rounded shoulders and a recessed grip.
            x, y, z = v[:3]
            shell = U.Mesh.Define(stage, f"/Gym/Seat{i}")
            edge = [
                (-0.139, -0.10),
                (0.139, -0.10),
                (0.139, 0.063),
                (0.133, 0.083),
                (0.112, 0.097),
                (0.075, 0.102),
                (-0.075, 0.102),
                (-0.112, 0.097),
                (-0.133, 0.083),
                (-0.139, 0.063),
            ]
            n = len(edge)
            shell.CreatePointsAttr(
                [
                    (x + u, y + dy + 0.18 * h * np.sign(y), z + h)
                    for dy in [-0.013, 0.013]
                    for u, h in edge
                ]
            )
            shell.CreateFaceVertexCountsAttr([n, n] + [4] * n)
            shell.CreateFaceVertexIndicesAttr(
                list(range(n))
                + list(range(2 * n - 1, n - 1, -1))
                + [
                    k
                    for j in range(n)
                    for k in (j, j + n, (j + 1) % n + n, (j + 1) % n)
                ]
            )
            shell.CreateSubdivisionSchemeAttr("none")
            bind(shell, v[6:], 0.31)
            cube(
                f"Grip{i}",
                (x, y - 0.006 * np.sign(y), z + 0.056),
                (0.042, 0.004, 0.008),
                (0.008, 0.025, 0.032),
            )
            continue
        cube(
            "Part%d" % i, v[:3], v[3:6], v[6:], glow=4 if name.startswith("led") else 0
        )
    steel = (0.13, 0.16, 0.19)
    for side in [-1, 1]:
        cube("Sill%d" % (side + 1), (2, side * 2.99, 0.48), (3.5, 0.04, 0.48), steel)
        cube(
            "Sky%d" % (side + 1),
            (2, side * 6, 1.8),
            (7, 0.02, 3),
            (0.53, 0.71, 1.0),
            glow=2.2,
        )
    for i in range(9):
        cube(
            "Truss%d" % i,
            (-1.25 + 0.81 * i, 0, 2.95),
            (0.04, 3, 0.065),
            steel,
            metal=0.6,
        )
    cube("Ceiling", (2, 0, 3.1), (3.5, 3.1, 0.05), (0.58, 0.58, 0.55))
    for j, x in enumerate([-1.15, 5.15]):
        rim = U.BasisCurves.Define(stage, "/Gym/Rim%d" % j)
        rim.CreateTypeAttr("linear")
        rim.CreateCurveVertexCountsAttr([49])
        rim.CreatePointsAttr(
            [
                (
                    x + (0.26 if j == 0 else -0.26) + 0.15 * np.cos(t),
                    0.15 * np.sin(t),
                    1.16,
                )
                for t in np.linspace(0, 2 * np.pi, 49)
            ]
        )
        rim.CreateWidthsAttr([0.016])
        rim.SetWidthsInterpolation("constant")
        bind(rim, (0.9, 0.075, 0.005))
        for side in [-1, 1]:
            net = U.BasisCurves.Define(stage, f"/Gym/Net{j}_{side + 1}")
            net.CreateTypeAttr("linear")
            net.CreateCurveVertexCountsAttr([9] * 14)
            pts = []
            for angle in np.linspace(0, 2 * np.pi, 14, endpoint=False):
                for h in np.linspace(0, 1, 9):
                    radius = 0.15 - 0.063 * np.sin(h * 2.15)
                    phi = angle + side * h * 0.89
                    pts.append(
                        (
                            x + (0.26 if j == 0 else -0.26) + radius * np.cos(phi),
                            radius * np.sin(phi),
                            1.16 - 0.24 * h,
                        )
                    )
            net.CreatePointsAttr(pts)
            net.CreateWidthsAttr([0.003])
            net.SetWidthsInterpolation("constant")
            bind(net, (0.88, 0.89, 0.86))
    for side in [-1, 1]:
        for j in range(5):
            x = -1.05 + 1.53 * j
            rail = U.BasisCurves.Define(stage, f"/Gym/Rail{side + 1}_{j}")
            rail.CreateTypeAttr("linear")
            rail.CreateCurveVertexCountsAttr([4])
            rail.CreatePointsAttr(
                [
                    (x, side * 1.72, 0.15),
                    (x, side * 1.72, 0.51),
                    (x, side * 2.6, 0.98),
                    (x, side * 2.6, 0.6),
                ]
            )
            rail.CreateWidthsAttr([0.021])
            rail.SetWidthsInterpolation("constant")
            bind(rail, (0.53, 0.56, 0.58), 0.21, 0.86)
    sun = L.DistantLight.Define(stage, "/Sun")
    sun.CreateIntensityAttr(5200)
    sun.CreateAngleAttr(1.6)
    sun.CreateColorAttr((1.0, 0.82, 0.64))
    sun.AddRotateXYZOp().Set((-61, 12, -24))
    dome = L.DomeLight.Define(stage, "/Ambient")
    dome.CreateIntensityAttr(240)
    for i in range(3):
        light = L.RectLight.Define(stage, "/Lamp%d" % i)
        light.AddTranslateOp().Set((i * 2, 0, 2.79))
        light.CreateWidthAttr(1.6)
        light.CreateHeightAttr(1.0)
        light.CreateIntensityAttr(4600)
        light.CreateColorAttr((0.88, 0.94, 1.0))
if native:
    rig = np.load(base / "rig.npz")
parts = []
for i, c in enumerate(a["colors"]):
    path = f"/Duck/B{rig['body'][i]}/M{i}" if native else f"/Duck/M{i}"
    obj = U.Mesh.Define(stage, path)
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(a[f"v{i}"].copy()))
    faces = a[f"f{i}"]
    obj.CreateFaceVertexCountsAttr([3] * len(faces))
    obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.flatten().astype("i")))
    obj.CreateSubdivisionSchemeAttr("none")
    bind(obj, tuple(c[:3] ** 2), 0.29, 0.17)
    parts.append(obj.AddTransformOp())
    if native:
        pose(parts[-1], a["pos"][i] - rig["x"][rig["body"][i]], a["rot"][i])
posts = []
for i in range(0 if native else 2):
    root = "/Post%d" % i
    posts.append(U.Xform.Define(stage, root).AddTranslateOp())
    for k, (z, r, h, col) in enumerate(
        [
            (0.18, 0.105, 0.36, (0.95, 0.072, 0.004)),
            (0.029, 0.106, 0.045, (0.012, 0.025, 0.04)),
            (0.25, 0.106, 0.022, (0.98, 0.96, 0.89)),
            (0.302, 0.106, 0.022, (0.98, 0.96, 0.89)),
            (0.36, 0.101, 0.009, (0.022, 0.032, 0.04)),
        ]
    ):
        obj = U.Cylinder.Define(stage, root + "/C%d" % k)
        obj.CreateRadiusAttr(r)
        obj.CreateHeightAttr(h)
        obj.AddTranslateOp().Set((0, 0, z))
        bind(obj, col, 0.55)


def camera(path, w, h, f):
    cam = U.Camera.Define(stage, path)
    cam.CreateHorizontalApertureAttr(20)
    cam.CreateVerticalApertureAttr(20 * h / w)
    cam.CreateFocalLengthAttr(f)
    cam.CreateClippingRangeAttr((0.025, 30))
    return cam.AddTransformOp(), rep.create.render_product(path, (w, h))


eye, rp = camera("/Eye", 640, 480, 6) if native else camera("/Eye", 320, 240, 10)
resolution = (1920, 1080) if os.getenv("DUCK_HD") == "1" else (1440, 810)
if os.getenv("DUCK_FREE") == "1" and not os.getenv("DUCK_HD"):
    resolution = (960, 540)
outside, rp2 = (
    camera("/Observer", *resolution, 17 if objects else 13)
    if native
    else camera("/Observer", 960, 540, 17)
)


def sensor(name, product):
    ann = rep.AnnotatorRegistry.get_annotator(name)
    ann.attach([product])
    return ann


rgb = sensor("rgb", rp)
depth = sensor("distance_to_image_plane", rp)
view = sensor("rgb", rp2)
params = sensor("CameraParams", rp) if os.getenv("DUCK_PIPE") == "1" else None


def update(pos, rot, origin, axes, pads, center):
    for op, x, r in zip(parts, pos, rot):
        pose(op, x, r)
    pose(eye, origin, axes)
    for op, xy in zip(posts, pads):
        op.Set((*xy, 0))
    target = np.r_[center, 0.19] + [0.38, 0, 0]
    loc = target + [-1.18, -1.12, 0.54]
    mat = (
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*loc), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    outside.Set(mat)
    return np.array(mat)


if native:
    from physical import serve

    serve(stage, app, base, a, rig, bind, pose, eye, outside, rgb, depth, view, params)
    app.close()
    raise SystemExit
update(a["pos"], a["rot"], a["eye"], a["axes"], [[1.0, 0.12], [2.5, -0.4]], [0, 0])
for _ in range(12):
    app.update()
rep.orchestrator.step(rt_subframes=2, delta_time=0.0)
from PIL import Image


def pixels(ann):
    return np.asarray(ann.get_data())[..., :3].copy()


Image.fromarray(pixels(rgb)).save(base / "eye.png")
Image.fromarray(pixels(view)).save(base / "view.png")
np.save(base / "depth.npy", depth.get_data())
stage.GetRootLayer().Export(str(base / "gym.usda"))
print("SENSORS READY", flush=True)
sock = os.getenv("DUCK_SOCKET", str(base / "kit.sock"))
with Listener(sock, family="AF_UNIX") as listener:
    while True:
        data = None
        with listener.accept() as conn:
            try:
                while True:
                    data = json.loads(conn.recv_bytes())
                    if data == "quit":
                        break
                    matrix = update(*data)
                    app.update()
                    app.update()  # Readback on this Kit build is one update behind scene edits.
                    conn.send_bytes(
                        matrix.astype("d").tobytes()
                        + pixels(rgb).tobytes()
                        + np.asarray(depth.get_data(), dtype="f").tobytes()
                        + pixels(view).tobytes()
                    )
            except (EOFError, BrokenPipeError, ConnectionResetError):
                pass
        if data == "quit":
            break
app.close()
