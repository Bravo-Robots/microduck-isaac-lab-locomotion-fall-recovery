"""One-time conversion of MJCF reference frames and cyclic joint targets."""

import numpy as np

from duckworld.arena import arena
from duckworld.control import command, tick
from rtx.prepare import visual

m, d, b, p = arena()
command(p)
for _ in range(50):
    tick(m, d, b, p)
ids = visual(m)
data = dict(
    x=d.xpos.copy(),
    anchor=d.xanchor.copy(),
    axis=d.xaxis.copy(),
    mass=m.body_mass,
    parent=m.body_parentid,
    body=m.geom_bodyid[ids],
    home=d.qpos[7:].copy(),
    head=m.cam_bodyid[0],
)
for i in [6, 15]:
    g = np.where((m.geom_bodyid == i) & (m.geom_contype > 0))[0][0]
    mesh = m.mesh(m.geom_dataid[g])
    v = m.mesh_vert[mesh.vertadr.item() : mesh.vertadr.item() + mesh.vertnum.item()]
    pts = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - d.xpos[i]
    data[f"foot{i}"] = np.array(
        [(pts.min(0) + pts.max(0)) / 2, np.ptp(pts, axis=0) / 2]
    )
command(p, 0.24)
qs = []
for _ in range(230):
    tick(m, d, b, p)
    qs.append(d.qpos[7:].copy())
qs = np.array(qs)
_, i, j = min(
    (np.linalg.norm(qs[i] - qs[j]), i, j)
    for i in range(75, 155)
    for j in range(i + 15, i + 36)
)
data["cycle"] = qs[i:j] - data["home"]
print(i, j, data["foot6"], data["head"], m.cam_bodyid, data["x"][1])
np.savez("build/rtx/rig.npz", **data)
