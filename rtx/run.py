"""Synchronise MuJoCo dynamics with Isaac Sim RGB-D observations."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from duckworld.arena import GOAL, arena
from duckworld.control import command, tick, yaw_of

from .link import capture, connect
from .motion import Dynamic, Tracks, detect
from .prepare import visual


def crossing(t, mirror, second=11.7):
    return np.array(
        [
            [1.12, mirror * np.clip((t - 5.8) * 0.16, -1.1, 1.1)],
            [2.58, mirror * np.clip((second - t) * 0.17, -1.1, 1.1)],
        ]
    )


def run(args):
    m, d, b, p = arena(crossing(0, args.mirror, args.second), moving=True)
    ids = visual(m)
    pads = {m.geom(f"pad{i}").id for i in range(2)}
    tracker = Tracks()
    planner = Dynamic(False)
    command(p)
    for _ in range(50):
        tick(m, d, b, p)
    rows = []
    status = "timeout"
    closest = 100
    contacts = 0

    def monitor(state):
        nonlocal contacts
        contacts += sum(c.geom1 in pads or c.geom2 in pads for c in state.contact)

    screen = None
    if not args.test:
        from .screen import Screen

        screen = Screen(args)
    with connect() as conn:
        start = time.perf_counter()
        for step in range(1500):
            t = step / 50
            pos = d.qpos[:2].copy()
            pads_xy = crossing(t, args.mirror, args.second)
            d.mocap_pos[:, :2] = pads_xy
            closest = min(closest, float(np.linalg.norm(pads_xy - pos, axis=1).min()))
            if step % 10 == 0:
                cam = d.cam("head_camera")
                mat, rgb, dep, view = capture(
                    conn,
                    d.geom_xpos[ids],
                    d.geom_xmat[ids],
                    cam.xpos,
                    cam.xmat,
                    pads_xy,
                    pos,
                )
                hits = detect(rgb, dep, cam.xpos, cam.xmat.reshape(3, 3))
                tracks = tracker.update(t, hits)
                best, paths, gap, cost = planner.plan(pos, yaw_of(d), tracks)
                if best < 0:
                    command(p)
                else:
                    command(p, planner.speed, 0, float(planner.rates[best]))
                rows.append(
                    dict(
                        t=t,
                        pos=pos,
                        tracks=tracks,
                        best=best,
                        gap=gap,
                        cost=cost,
                        paths=paths,
                        truth=pads_xy,
                    )
                )
                sensor = rgb
                if step % 100 == 0:
                    print(
                        t,
                        pos.round(2),
                        best,
                        [
                            (q["id"], q["xy"].round(2), q["vel"].round(2))
                            for q in tracks
                        ],
                        flush=True,
                    )
                if screen and not screen.draw(view, mat, sensor, rows, t):
                    status = "closed"
                    break
            if np.linalg.norm(pos - GOAL) < 0.18:
                status = "goal"
                break
            if abs(pos[1]) > 1.35 or pos[0] > 4.55 or d.qpos[2] < 0.055:
                status = "exit_or_fall"
                break
            tick(m, d, b, p, monitor)
            if contacts:
                status = "contact"
                break
    if screen:
        screen.close()
    report = dict(
        status=status,
        seconds=t,
        contacts=contacts,
        min_center_m=closest,
        wall_s=time.perf_counter() - start,
        mirror=args.mirror,
        second=args.second,
    )
    print(report, flush=True)
    Path(args.output + ".json").write_text(
        json.dumps(dict(**report, decisions=rows), default=lambda x: x.tolist())
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--second", type=float, default=11.7)
    ap.add_argument("--mirror", type=int, choices=[-1, 1], default=1)
    ap.add_argument("--output", default="build/rtx/run")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--ready", action="store_true")
    run(ap.parse_args())
