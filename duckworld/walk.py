"""One physical rollout drives the live window, video and metrics."""

import mujoco as mj
import numpy as np

from .arena import GOAL, LIMIT, POSTS, RADIUS, arena
from .control import command, tick, yaw_of
from .navigation import Planner
from .vision import Memory, detect


def run(
    view=None,
    posts=POSTS,
    timeout=32,
    straight=False,
    guided=True,
    vision=False,
    lighting="day",
):
    m, d, b, p = arena(posts, lighting=lighting)
    planner = Planner(guided, incremental=vision)
    memory = Memory()
    if vision:
        sensor = mj.Renderer(m, 240, 320)
        cam = d.cam("head_camera")
        if view:
            view.vision = True
    command(p)
    for _ in range(50):
        tick(m, d, b, p)
    if view:
        view.start(m)
    records = []
    history = []
    poses = []
    end = "timeout"
    contacts = 0
    pad_ids = {m.geom(f"pad{i}").id for i in range(len(posts))}

    def monitor(state):
        nonlocal contacts
        for con in state.contact:
            if int(con.geom1) in pad_ids or int(con.geom2) in pad_ids:
                contacts += 1

    selected = 3
    for step in range(timeout * 50):
        pos = d.qpos[:2].copy()
        history.append(pos)
        poses.append(d.qpos.tolist())
        if step % 10 == 0:
            info = {}
            if vision:
                # The policy only sees projected detections. Simulation geometry
                # is reserved for contact scoring and post-run evaluation.
                sensor.update_scene(d, camera="head_camera")
                rgb = sensor.render()
                before = memory.version
                visible = memory.observe(
                    detect(rgb, cam.xpos, cam.xmat.reshape(3, 3), RADIUS)
                )
                known = memory.landmarks()
                sensed = np.array([v["xy"] for v in known]).reshape(-1, 2)
                if memory.version != before:
                    planner.route = None
                info = dict(visible=visible, known=known, revision=memory.version)
                if view:
                    view.sensor_rgb = rgb.copy()
            else:
                sensed = posts
            selected, paths, gap, cost = planner.choose(pos, yaw_of(d), sensed)
            if straight:
                selected = 3
            if selected < 0:
                end = "blocked"
                break
            command(p, planner.speed, 0, float(planner.rates[selected]))
            records.append(
                dict(
                    step=step,
                    **info,
                    position=pos.tolist(),
                    yaw=yaw_of(d),
                    selected=selected,
                    gap=gap.tolist(),
                    cost=cost.tolist(),
                    paths=paths.tolist(),
                )
            )
        if view and step % 2 == 0:
            if not view.frame(m, d, step, records[-1], history):
                end = "closed"
                break
        # End the simulated episode before crossing the decorative backboard.
        if vision and pos[0] >= 4.55:
            end = "endline_stop"
            break
        if np.linalg.norm(pos - GOAL) < 0.18:
            end = "goal"
            break
        if (
            abs(pos[1]) > LIMIT
            or d.qpos[2] < 0.055
            or 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2) < 0.35
        ):
            end = "exit_or_fall"
            break
        tick(m, d, b, p, monitor)
        if contacts:
            end = "contact"
            break
    if vision:
        sensor.close()
    if view:
        view.finish(end)
    hist = np.array(history)
    return dict(
        poses=poses,
        vision=vision,
        lighting=lighting,
        status=end,
        seconds=step / 50,
        final=hist[-1].tolist(),
        distance=float(np.linalg.norm(np.diff(hist, axis=0), axis=1).sum()),
        min_center_distance=float(np.linalg.norm(hist[:, None] - posts, axis=2).min()),
        contact_samples=contacts,
        decisions=records,
        history=hist.tolist(),
    )


if __name__ == "__main__":
    r = run()
    print({k: v for k, v in r.items() if k not in ("history", "decisions", "poses")})
    print(
        [
            (a["step"], np.round(a["position"], 2), round(a["yaw"], 2), a["selected"])
            for a in r["decisions"][::5]
        ]
    )
