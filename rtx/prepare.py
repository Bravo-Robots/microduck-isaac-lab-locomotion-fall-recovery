"""Export static architecture and indexed robot meshes for the Kit process."""

from pathlib import Path

import numpy as np

from duckworld.arena import arena, timber
from duckworld.control import command, tick


def visual(m):
    return np.flatnonzero(
        (m.geom_group == 2) & (m.geom_dataid >= 0) & (m.geom_bodyid != 0)
    )


if __name__ == "__main__":
    out = Path("build/rtx")
    out.mkdir(parents=True, exist_ok=True)
    timber(out / "maple.png", "day")
    m, d, b, p = arena()
    command(p)
    for _ in range(50):
        tick(m, d, b, p)
    ids = visual(m)
    data = dict(
        colors=m.mat_rgba[m.geom_matid[ids]],
        pos=d.geom_xpos[ids],
        rot=d.geom_xmat[ids],
        eye=d.cam("head_camera").xpos,
        axes=d.cam("head_camera").xmat,
    )
    for j, i in enumerate(ids):
        mesh = m.mesh(m.geom_dataid[i])
        for tag, array, start, count in [
            ("v", m.mesh_vert, mesh.vertadr, mesh.vertnum),
            ("f", m.mesh_face, mesh.faceadr, mesh.facenum),
        ]:
            data[f"{tag}{j}"] = array[start.item() : start.item() + count.item()]
    boxes = []
    for i in np.flatnonzero((m.geom_bodyid == 0) & (m.geom_type == 6)):
        boxes.append(
            [m.geom(i).name, *d.geom_xpos[i], *m.geom_size[i], *m.geom_rgba[i, :3]]
        )
    np.savez(out / "scene.npz", **data, boxes=boxes)
    print(len(boxes), len(ids), data["eye"])
