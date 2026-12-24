"""Sensor-driven control client. Only the Kit server owns physical actors."""

import argparse
import json
import os
import socket
import struct
import time
from pathlib import Path

import numpy as np

from rtx.link import connect, unpack

from .policy import Memory, Navigator, observe


def run(args):
    memory = Memory(args.course == "objects")
    free = os.getenv("DUCK_FREE") == "1"
    args.hz = int(os.environ["DUCK_HZ"]) if free else 5
    nav = Navigator(args.hz, crossing_guard=os.getenv("DUCK_BALANCE") == "1")
    rows = []
    action = [0.0, 0.0]
    status = "timeout"
    screen = None
    if not args.test:
        from rtx.screen import Screen

        screen = Screen(args)
    stream = bool(os.getenv("DUCK_DYNAMICS"))
    with connect() as con, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as controls:
        if stream:
            from rtx.buffers import Frames

            frames = Frames()
        start = time.perf_counter()
        if screen:
            screen.epoch = start
        limit = 60 * args.hz if free else 240 if args.course == "objects" else 180
        pending = False
        for i in range(limit):
            t = i / args.hz
            if not pending:
                con.send_bytes(json.dumps(action).encode())
            info = json.loads(con.recv_bytes())
            t = info.get("sim_time", t)
            packet = con.recv_bytes()
            mat, rgb, dep, view = unpack(frames.read(packet) if stream else packet)
            if "rgb_crc" in info:
                info["arrival_s"] = time.perf_counter() - start
            # Request the next image before processing this one. Commands go
            # straight to the 50 Hz worker, independently of the image channel.
            early = (
                stream
                and i > 0
                and i + 1 < limit
                and not (screen and screen.paused)
                and t < float(os.getenv("DUCK_SECONDS", "60"))
            )
            if early:
                con.send_bytes(b"[0,0]")
            recovering = info.get("balance", "MARCHA") != "MARCHA"
            if recovering:
                # The optical axis can point into the floor. Discard stale associations.
                memory = Memory(True)
                nav.history.clear()
                nav.back = nav.stuck = nav.hold = 0
            hits = (
                []
                if recovering
                else observe(
                    rgb,
                    dep,
                    np.array(info["origin"]),
                    np.array(info["axes"]),
                    separate="balance" in info,
                )
            )
            tracks = memory.update(t, hits)
            pos = np.array(info["pos"][:2])
            row = nav.plan(pos, info["yaw"], tracks, info.get("interval_cs", 0) / 100)
            if recovering:
                row.update(best=-1, speed=0.0, rate=0.0, mode=info["balance"])
            row.update(t=t, physical=info)
            rows.append(row)
            action = [row["speed"], row["rate"]]
            if stream:
                controls.sendto(
                    struct.pack("!dd", *action), os.environ["DUCK_DYNAMICS"] + ".cmd"
                )
            if i == 0 or int(t) != int(rows[-2]["t"]):
                if free:
                    print(
                        "BALL",
                        np.round(info["balls"], 2).ravel(),
                        info["up"],
                        flush=True,
                    )
                print(
                    t,
                    pos.round(2),
                    round(info["yaw"], 2),
                    row["mode"],
                    row["best"],
                    [(q["kind"], q["xy"].round(2).tolist()) for q in tracks],
                    flush=True,
                )
            if info.get("balance") == "SIN APOYO":
                status = "recovery_timeout"
            elif free and "balance" not in info and info["up"] < 0.65:
                status = "fall"
            elif any(
                "/Ground" not in pair
                and not (
                    "rgb_crc" in info
                    and any(p.startswith("/Pass") or p == "/Ramp" for p in pair)
                )
                for pair in info["contacts"]
            ):
                status = "contact"
            elif recovering:
                pass
            elif np.linalg.norm(pos - [3.65, 0]) < 0.17:
                status = "goal"
            elif abs(pos[1]) > 1.3 or info["pos"][2] < 0.07 or pos[0] < -0.35:
                status = "exit"
            if t >= float(os.getenv("DUCK_SECONDS", "60")) and status == "timeout":
                if "DUCK_SECONDS" in os.environ:
                    status = "benchmark_end"
                else:
                    break
            # One request in flight overlaps Kit with presentation. The action
            # always uses the latest RGB-D packet, never a queued old frame.
            pending = early or bool(
                free
                and screen
                and not screen.paused
                and i + 1 < limit
                and status == "timeout"
            )
            if pending and not early:
                con.send_bytes(json.dumps(action).encode())
            if screen and not screen.draw(view, mat, rgb, rows, t):
                if pending:
                    con.recv_bytes()
                    con.recv_bytes()
                status = "closed"
                break
            if stream and screen and not args.headless and not screen.presenter:
                info["present_s"] = time.perf_counter() - start
            if status != "timeout":
                if pending:
                    con.recv_bytes()
                    con.recv_bytes()
                break
        elapsed = time.perf_counter() - start
        con.send_bytes(b'"quit"')
    if screen:
        screen.close()
    report = dict(
        status=status,
        seconds=t,
        wall_s=elapsed,
        fps=len(rows) / elapsed,
        plans=len(rows),
        recoveries=nav.recoveries,
        scenario=args.course,
        seed=os.getenv("DUCK_SEED"),
        hz=args.hz if "sim_time" not in info else None,
        free_base=free,
    )
    print(report, flush=True)
    Path(args.output + ".json").write_text(
        json.dumps(dict(**report, decisions=rows), default=lambda x: x.tolist())
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for flag in ["test", "headless", "ready", "video", "cinema"]:
        ap.add_argument("--" + flag, action="store_true")
    ap.add_argument(
        "--course", default="standard", choices=["standard", "blocked", "objects"]
    )
    ap.add_argument("--output", default="build/rtx/native")
    run(ap.parse_args())
