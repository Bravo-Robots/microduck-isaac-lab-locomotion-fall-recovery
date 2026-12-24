"""Live MuJoCo court with a projected route fan, head camera and decision inspector."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .arena import GOAL
from .calibrate import RATES
from .course import layout
from .scene import ROOT
from .walk import run

MINT = "#55f6c1"
BLUE = "#91c6ff"
RED = "#ff6556"
LIGHT = "#f1f5f8"
MUTED = "#9aafbc"
WIDTH, HEIGHT = 1280, 720


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


class Live:
    def __init__(self, window=True, video=None):
        self.vision = False
        self.window = window
        self.video = video
        self.frames = 0
        self.fonts = [font(13), font(15, True), font(20, True), font(26, True)]
        self.paused = False
        self.request_close = False
        self.top_down = False
        self.wide = False
        self.break_at = None
        self.pause_total = 0.0
        self.current_step = 0

    def start(self, m):
        self.camera = mj.MjvCamera()
        self.camera.distance = 1.36
        self.camera.azimuth = 48
        self.camera.elevation = -37
        self.renderer = mj.Renderer(m, 560, 960)
        self.eye = None if self.vision else mj.Renderer(m, 210, 280)
        if self.video:
            import imageio.v2 as imageio

            self.writer = imageio.get_writer(
                self.video, fps=25, codec="libx264", quality=8, macro_block_size=1
            )
        if self.window:
            import glfw
            from OpenGL import GL

            self.gl = GL
            self.glfw = glfw
            if not glfw.init():
                raise RuntimeError("No display. Use --headless --video.")
            self.win = glfw.create_window(
                WIDTH, HEIGHT, "MicroDuck  |  Predictive Gym", None, None
            )
            if not self.win:
                raise RuntimeError("GLFW window creation failed")
            glfw.make_context_current(self.win)
            glfw.swap_interval(0)
            glfw.set_key_callback(self.win, self.key)
            glfw.make_context_current(None)
        self.start_time = time.perf_counter()
        self.last = None
        self.t0 = None

    def key(self, window, key, scancode, action, mods):
        if action != self.glfw.PRESS:
            return
        if key == self.glfw.KEY_ESCAPE:
            self.request_close = True
        if key == self.glfw.KEY_SPACE:
            self.paused = not self.paused
            self.break_at = None
        if key == self.glfw.KEY_C:
            self.top_down, self.wide = not (self.top_down or self.wide), self.top_down
        if key == self.glfw.KEY_N:
            self.break_at = (self.current_step // 10 + 1) * 10
            self.paused = False

    def display(self, canvas):
        glfw = self.glfw
        gl = self.gl
        glfw.make_context_current(self.win)
        w, h = glfw.get_framebuffer_size(self.win)
        gl.glViewport(0, 0, w, h)
        gl.glWindowPos2i(0, h)
        gl.glPixelZoom(w / WIDTH, -h / HEIGHT)
        gl.glDrawPixels(WIDTH, HEIGHT, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, canvas.tobytes())
        glfw.swap_buffers(self.win)
        glfw.poll_events()
        glfw.make_context_current(None)
        return not (self.request_close or glfw.window_should_close(self.win))

    def project(self, xy):
        # MuJoCo's two eye cameras share a frustum. Use the midpoint for mono rendering.
        cams = self.renderer.scene.camera
        cam = cams[0]
        origin = (cams[0].pos + cams[1].pos) * 0.5
        points = np.c_[xy, np.full(len(xy), 0.009)] - origin
        z = points @ cam.forward
        scale = 560 * cam.frustum_near / (cam.frustum_top - cam.frustum_bottom)
        return (
            np.column_stack(
                (
                    480 + scale * (points @ np.cross(cam.forward, cam.up)) / z,
                    280 - scale * (points @ cam.up) / z,
                )
            )
            .astype(int)
            .tolist()
        )

    def frame(self, m, d, step, record, history):
        self.current_step = step
        if self.break_at is not None and step >= self.break_at:
            self.paused, self.break_at = True, None
        self.camera.azimuth = 90 if self.top_down else 48
        self.camera.elevation = -89 if self.top_down else -37
        self.camera.distance = 1.65 if self.top_down else 1.36
        pos = d.qpos[:2]
        paths = np.array(record["paths"])
        chosen = record["selected"]
        gap = record["gap"]
        self.camera.lookat[:] = [pos[0] + 0.14, pos[1], 0.095]
        if self.wide:
            self.camera.azimuth, self.camera.elevation, self.camera.distance = (
                32,
                -15,
                2.15,
            )
            self.camera.lookat[:] = [pos[0] + 0.65, pos[1], 0.32]
        self.renderer.update_scene(d, camera=self.camera)
        scene = Image.fromarray(self.renderer.render())
        if self.vision:
            # Show exactly the exposure that caused the current decision.
            head = Image.fromarray(self.sensor_rgb).resize((280, 210))
            boxes = ImageDraw.Draw(head)
            for hit in record["visible"]:
                x, y, w, h = [int(v * 0.875) for v in hit["box"]]
                col = MINT if hit["confirmed"] else "#ffd45c"
                boxes.rectangle((x, y, x + w, y + h), outline=col, width=2)
                tx = min(190, max(0, x))
                ty = max(0, y - 18)
                boxes.rectangle((tx, ty, tx + 89, ty + 17), fill="#0a141c")
                boxes.text(
                    (tx + 2, ty),
                    f"P{hit['id']}  {hit['distance']:.2f} m",
                    fill=col,
                    font=self.fonts[0],
                )
        else:
            self.eye.update_scene(d, camera="head_camera")
            head = Image.fromarray(self.eye.render())
        draw = ImageDraw.Draw(scene, "RGBA")

        def line(points, color, width):
            draw.line(
                [tuple(a) for a in self.project(points)],
                fill=color,
                width=width,
                joint="curve",
            )

        line(np.asarray(history[-120:]), (255, 255, 255, 165), 3)
        for j, path in enumerate(paths):
            if j == chosen:
                continue
            color = (255, 55, 43, 225) if gap[j] < 0.035 else (28, 116, 227, 195)
            line(path[2:], color, 3)
        line(paths[chosen, 2:], (0, 53, 43, 210), 10)
        line(paths[chosen, 2:], MINT, 6)
        for j, path in enumerate(paths):
            x, y = self.project(path[-1:])[0]
            r = 7 if j == chosen else 4
            draw.ellipse(
                (x - r, y - r, x + r, y + r),
                fill=MINT if j == chosen else RED if gap[j] < 0.035 else BLUE,
                outline="#142330",
            )
        canvas = Image.new("RGB", (WIDTH, HEIGHT), "#0a141c")
        canvas.paste(scene, (0, 64))
        canvas.paste(head, (980, 66))
        draw = ImageDraw.Draw(canvas)

        def label(x, y, msg, c=LIGHT, f=0):
            draw.text((x, y), msg, font=self.fonts[f], fill=c)

        label(22, 16, "MICRODUCK", MINT, 3)
        label(232, 21, "GIMNASIO PREDICTIVO", LIGHT, 2)
        label(
            694,
            23,
            f"{step * 0.02:05.2f} s     /     META  {np.linalg.norm(pos - GOAL):.2f} m",
            LIGHT,
            1,
        )
        if self.vision:
            label(980, 12, "CÁMARA RGB    /    5 Hz", MINT, 1)
            label(
                980,
                36,
                f"{len(record['visible'])} visibles   ·   {len(record['known'])} en memoria   ·   Rev. {record['revision']}",
                MUTED,
            )
            draw.rounded_rectangle((12, 72, 248, 104), 6, fill="#0b1821")
            label(21, 79, f"PLAN {step // 10 + 1:03d}    /    SIN MAPA", MINT, 1)
        else:
            label(980, 24, "MAPA CONOCIDO", MUTED, 1)
        label(980, 296, "PRÓXIMOS 2 SEGUNDOS", LIGHT, 1)
        label(980, 327, "Giro (rad/s)       Margen       Coste", MUTED)
        for j, w in enumerate(RATES):
            y = 351 + 32 * j
            col = MINT if j == chosen else RED if gap[j] < 0.035 else BLUE
            if j == chosen:
                draw.rounded_rectangle((974, y - 4, 1266, y + 22), 5, fill="#143b36")
            label(982, y, f"{w:+.2f}", col, 1)
            label(1073, y, f"{100 * gap[j]:+.1f} cm", col, 1)
            label(
                1181,
                y,
                "VETO" if gap[j] < 0.035 else f"{record['cost'][j]:.3f}",
                col,
                1,
            )
        label(980, 584, "Margen mínimo exigido   3,5 cm", MUTED)
        label(980, 610, "Se elige el menor coste viable.", LIGHT)
        for x, col, txt in [
            (22, MINT, "Elegida"),
            (143, BLUE, "Alternativa"),
            (292, RED, "Descartada"),
            (458, LIGHT, "Recorrido"),
        ]:
            draw.line((x, 651, x + 22, 651), fill=col, width=4)
            label(x + 30, 642, txt, col, 1)
        label(
            23,
            682,
            "50 Hz   /   Plan 5 Hz     ·     Espacio: pausa     ·     N: paso     ·     C: cámara     ·     Esc: salir",
            MUTED,
        )

        # In camera mode never reveal undetected obstacles on the minimap.
        def point(v):
            return (int(700 + v[0] * 130), int(672 - v[1] * 36))

        draw.rectangle((680, 630, 1250, 714), outline="#314857")
        marks = (
            record["known"]
            if self.vision
            else [dict(id=i + 1, xy=v) for i, v in enumerate(self.posts)]
        )
        visible_ids = {v["id"] for v in record.get("visible", [])}
        for mark in marks:
            x, y = point(mark["xy"])
            color = MINT if mark["id"] in visible_ids else "#ff9e59"
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
            draw.text((x + 7, y - 10), f"P{mark['id']}", font=self.fonts[0], fill=color)
        draw.line([point(v) for v in paths[chosen]], fill=MINT, width=2)
        x, y = point(GOAL)
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=MINT, width=2)
        if len(history) > 1:
            draw.line([point(v) for v in history], fill=LIGHT, width=2)
        x, y = point(pos)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=MINT)
        self.last = canvas
        if self.video:
            self.writer.append_data(np.asarray(canvas))
            if step == 180:
                canvas.save(Path(self.video).with_suffix(".jpg"), quality=95)
        self.frames += 1
        if self.window:
            if not self.display(canvas):
                return False
            if self.t0 is None:
                self.t0 = time.perf_counter()
            pause = time.perf_counter()
            if self.paused:
                frozen = canvas.copy()
                overlay = ImageDraw.Draw(frozen)
                overlay.rectangle((0, 0, 960, 63), fill="#0b302e")
                overlay.text(
                    (22, 19),
                    "PAUSA    /    Espacio para caminar    ·    N para avanzar una decisión",
                    font=self.fonts[2],
                    fill=MINT,
                )
                if not self.display(frozen):
                    return False
            while self.paused:
                self.glfw.wait_events_timeout(0.05)
                if self.request_close or self.glfw.window_should_close(self.win):
                    return False
            waited = time.perf_counter() - pause
            self.t0 += waited
            self.pause_total += waited
            time.sleep(max(0, self.t0 + step * 0.02 - time.perf_counter()))
        return True

    def finish(self, end):
        self.elapsed = time.perf_counter() - self.start_time - self.pause_total
        if self.last is not None:
            draw = ImageDraw.Draw(self.last)
            draw.rectangle((0, 0, 960, 63), fill="#102f2c")
            draw.text(
                (25, 14),
                "META ALCANZADA" if end == "goal" else end.upper(),
                font=self.fonts[3],
                fill=MINT,
            )
            if self.video:
                for _ in range(25):
                    self.writer.append_data(np.asarray(self.last))
            if self.window and end != "closed":
                for _ in range(35):
                    if not self.display(self.last):
                        break
                    time.sleep(0.04)
        if self.video:
            self.writer.close()
        self.renderer.close()
        if self.eye is not None:
            self.eye.close()
        if self.window:
            self.glfw.destroy_window(self.win)
            self.glfw.terminate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--video", type=str)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/live.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--local-only", action="store_true", help="Disable the global route guide"
    )
    parser.add_argument(
        "--ready", action="store_true", help="Start paused for inspection"
    )
    parser.add_argument("--overhead", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--known-map", action="store_true", help="Reference mode only")
    parser.add_argument("--lighting", choices=["day", "late"], default="day")
    args = parser.parse_args()
    if args.video:
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
    view = Live(not args.headless, args.video)
    view.paused = args.ready and not args.headless
    view.top_down = args.overhead
    view.wide = args.wide
    scene_posts = layout(args.seed)
    if args.known_map:
        view.posts = scene_posts
    result = run(
        view,
        posts=scene_posts,
        guided=not args.local_only,
        vision=not args.known_map,
        lighting=args.lighting,
    )
    result.update(seed=args.seed, guided=not args.local_only)
    result.update(wall_s=view.elapsed, fps=view.frames / view.elapsed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result))
    print(
        {k: v for k, v in result.items() if k not in ("decisions", "history", "poses")}
    )


if __name__ == "__main__":
    main()
