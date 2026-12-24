"""Bake the Rocketbox skin to vertex caches with Blender 4.5 in background mode."""

from pathlib import Path

import bpy as b
import numpy as np

root = Path("build/rocket").resolve()
out = Path("native/people")


def load(file):
    b.ops.wm.read_factory_settings(use_empty=True)
    b.ops.import_scene.fbx(filepath=str(root / file))
    return next(o for o in b.data.objects if o.type == "ARMATURE")


for n, (avatar, sex, end) in enumerate(
    [("Sports_Female_02", "f", 46), ("Sports_Male_04", "m", 45)]
):
    arm = load(avatar + ".fbx")
    mesh = next(o for o in b.data.objects if o.type == "MESH")
    m = mesh.data
    m.calc_loop_triangles()
    faces = np.array([list(tri.vertices) for tri in m.loop_triangles], dtype=np.int32)
    loops = np.array([list(tri.loops) for tri in m.loop_triangles])
    uv = np.array([v.uv[:] for v in m.uv_layers.active.data], dtype="f")[loops]
    mats = np.array([tri.material_index for tri in m.loop_triangles])
    names = [mat.name for mat in m.materials]
    rest = {
        bone.name: np.array(
            (arm.matrix_world @ bone.matrix_local).inverted() @ mesh.matrix_world
        )
        for bone in arm.data.bones
    }
    vs = np.array([list(v.co) + [1] for v in m.vertices])
    groups = {}
    for v in m.vertices:
        for g in v.groups:
            key = mesh.vertex_groups[g.group].name
            if key in rest and g.weight > 0:
                groups.setdefault(key, []).append((v.index, g.weight))
    source = load(sex + "_walk_slow_01.max.fbx")
    frames = []
    for f in range(1, end + 1):
        b.context.scene.frame_set(f)
        skin = np.zeros_like(vs)
        for key, pairs in groups.items():
            idx, w = np.array(pairs).T
            idx = idx.astype(int)
            bone = source.pose.bones[key]
            transform = np.array(source.matrix_world @ bone.matrix) @ rest[key]
            skin[idx] += (vs[idx] @ transform.T) * w[:, None]
        assert skin[:, 3].min() > 0.01
        pts = skin[:, :3] / skin[:, 3, None]
        pts[:, 1] -= (source.matrix_world @ source.pose.bones["Bip01 Pelvis"].head).y
        pts[:, 2] -= pts[:, 2].min()
        frames.append(pts)
    idle = load(sex + "_idle_breathe_01.max.fbx")
    b.context.scene.frame_set(1)
    skin = np.zeros_like(vs)
    for key, pairs in groups.items():
        idx, w = np.array(pairs).T
        idx = idx.astype(int)
        transform = (
            np.array(idle.matrix_world @ idle.pose.bones[key].matrix) @ rest[key]
        )
        skin[idx] += (vs[idx] @ transform.T) * w[:, None]
    still = skin[:, :3] / skin[:, 3, None]
    still[:, :2] -= np.array(idle.matrix_world @ idle.pose.bones["Bip01 Pelvis"].head)[
        :2
    ]
    still[:, 2] -= still[:, 2].min()
    frames = np.array(frames, dtype="f")
    stride = [1.33089, 1.20406][n]
    print("BAKED", names, frames.min((0, 1)), frames.max((0, 1)), stride)
    np.savez_compressed(
        out / f"athlete{n}.npz",
        frames=frames[:-1],
        still=still.astype("f"),
        stride=stride,
        faces=faces,
        uv=uv,
        mats=mats,
        names=names,
    )
