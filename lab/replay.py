"""Render recorded PhysX rigid transforms. MuJoCo supplies the meshes and camera only."""

import json
import os
from pathlib import Path

import imageio.v2 as io
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from duckworld.arena import arena
from duckworld.control import command, tick
from rtx.prepare import visual


def render(folder):
    examples = dict(np.load(folder / "examples.npz"))
    logs = {"trace": np.load(folder / "eval.npz")["trace"]}
    rows = json.loads((folder / "eval.json").read_text())["episodes"]
    path = folder / "landing.npz"
    clock = np.load(path)["clock"] if path.exists() else None
    correction_path = folder / "corrections.npz"
    correction = (
        np.load(correction_path)["radians"] if correction_path.exists() else None
    )
    m, d, b, p = arena(posts=[])
    command(p)
    for _ in range(50):
        tick(m, d, b, p)
    ids = visual(m)
    body = m.geom_bodyid[ids]
    offset = d.geom_xpos[ids] - d.xpos[body]
    rot = d.geom_xmat[ids].reshape(-1, 3, 3).copy()
    cam = mj.MjvCamera()
    cam.distance = 0.70
    cam.azimuth = -65
    cam.elevation = -20
    opt = mj.MjvOption()
    opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    with (
        mj.Renderer(m, height=448, width=800) as renderer,
        io.get_writer(folder / "replay.mp4", fps=25, quality=8) as video,
    ):
        for j, index in enumerate(examples["indices"]):
            row = rows[index]
            a = np.deg2rad(row["grade"])
            c, s = np.cos(a), np.sin(a)
            ramp = np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
            origin = np.array([0.0, 0.0, 0.45])
            for i in range(0, len(examples["bodies"]), 2):
                frame = examples["bodies"][i, j].astype(float)
                R = np.empty((15, 9))
                for mat, link in zip(R, frame, strict=True):
                    mj.mju_quat2Mat(mat, link[[6, 3, 4, 5]])
                r = R.reshape(-1, 3, 3)[body - 1]
                d.geom_xpos[ids] = (
                    origin + frame[body - 1, :3] + np.einsum("nij,nj->ni", r, offset)
                )
                d.geom_xmat[ids] = (r @ rot).reshape(-1, 9)
                target = origin + frame[0, :3]
                cam.lookat[:] = target if not i else 0.85 * cam.lookat + 0.15 * target
                renderer.update_scene(d, camera=cam, scene_option=opt)
                scene = renderer.scene
                for y, width, color, z in [
                    (0, 1.3, [0.10, 0.28, 0.31, 1], -0.04),
                    (-0.13, 0.009, [0.9, 0.78, 0.42, 1], -0.039),
                    (0.38, 0.009, [0.9, 0.78, 0.42, 1], -0.039),
                ]:
                    mj.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mj.mjtGeom.mjGEOM_BOX,
                        np.array([1.5, width, 0.04]),
                        origin + ramp @ [0, y, z],
                        ramp.flatten(),
                        np.array(color, np.float32),
                    )
                    scene.ngeom += 1
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                t = logs["trace"][i, index]
                name = f"Costado {row['spawn']}" if row["spawn"] else "Inicio de pie"
                result = "superado" if row["passed"] else "fallido"
                draw.rectangle((0, 0, 800, 37), fill="#0b1c2a")
                draw.text(
                    (14, 8),
                    f"MicroDuck   /   Isaac Lab    {row['grade']:+.0f}°    •    {name} #{index}    /    Ensayo {result}",
                    font=font,
                    fill="#63efd4",
                )
                draw.rectangle((0, 406, 800, 448), fill="#0b1c2a")
                draw.text(
                    (14, 417),
                    f"{(i + 1) / 50:4.2f} s     Carga I/D   {t[5]:.2f} / {t[6]:.2f} N     Deslizamiento I/D   {100 * t[9]:.1f} / {100 * t[10]:.1f} cm/s",
                    font=font,
                    fill="white",
                )
                if clock is not None and row["spawn"]:
                    phase, rate, enabled = clock[i, index]
                    label = "Incorporación"
                    if enabled:
                        label = (
                            "Transferencia"
                            if phase == 0
                            else f"Fase {phase % 20 * 5:02.0f}%   /   ritmo ×{rate:.2f}"
                        )
                    draw.rectangle((0, 369, 800, 405), fill="#102f40")
                    draw.text((14, 375), label, font=font, fill="#63efd4")
                    for k, name in enumerate(("Izq.", "Der.")):
                        x = 325 + 230 * k
                        draw.text((x, 375), name, font=font, fill="white")
                        draw.rectangle((x + 44, 380, x + 204, 392), fill="#28495b")
                        share = t[5 + k] / max(0.15, t[5] + t[6])
                        draw.rectangle(
                            (x + 44, 380, x + 44 + 160 * share, 392),
                            fill="#ffba59" if k else "#63efd4",
                        )
                if correction is not None:
                    peak = np.rad2deg(np.max(np.abs(correction[i, index])))
                    draw.rectangle((0, 38, 312, 69), fill="#102f40")
                    draw.text(
                        (12, 43),
                        f"PPO 50 Hz   ·   Ajuste máx. {peak:.2f}°",
                        font=font,
                        fill="#ffba59",
                    )
                if i == 60 and j == 0:
                    img.save(folder / "preview.jpg", quality=95)
                video.append_data(np.asarray(img))


if __name__ == "__main__":
    render(Path(os.getenv("TRACE_DIR", "evidence/curriculum")))
