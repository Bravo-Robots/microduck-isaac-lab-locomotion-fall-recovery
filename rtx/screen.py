"""Operator view. Draw only sensor tracks and predictions, never scenario poses."""

import os
import time
from collections import deque
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from duckworld.calibrate import RATES
from duckworld.live import BLUE, LIGHT, MINT, MUTED, RED, font


class Screen:
    def __init__(self, args):
        self.args = args
        self.hz = getattr(args, "hz", 5)
        self.paused = args.ready and not args.headless
        self.exit = False
        self.large = False
        self.cinema = None
        self.fonts = [font(13), font(15, True), font(20, True)]
        self.clip = None
        if args.video and os.getenv("DUCK_DYNAMICS"):
            from .clip import Clip

            self.clip = Clip(args.output + ".mp4")
        elif args.video:
            import imageio.v2 as io

            self.writer = io.get_writer(
                args.output + ".mp4",
                fps=self.hz,
                codec="libx264",
                quality=8,
                macro_block_size=1,
            )
        self.presenter = None
        self.sdl = None
        if (
            not args.headless
            and os.getenv("DUCK_DYNAMICS")
            and not os.getenv("DUCK_TK")
        ):
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame

            from .presenter import Presenter

            self.sdl = pygame
            self.presenter = Presenter(self)
        elif not args.headless:
            import tkinter as tk

            self.root = tk.Tk()
            self.root.title("MicroDuck  /  Isaac Sim RTX")
            self.label = tk.Label(self.root, borderwidth=0)
            self.label.pack()
            self.root.bind(
                "<space>", lambda _: setattr(self, "paused", not self.paused)
            )
            self.root.bind("<f>", lambda _: self.toggle_view())
            self.root.bind("<Escape>", lambda _: setattr(self, "exit", True))
            self.root.protocol("WM_DELETE_WINDOW", lambda: setattr(self, "exit", True))
        self.start = None
        self.arrivals = deque(maxlen=16)

    def toggle_view(self):
        self.large = not self.large
        if self.sdl:
            self.surface = (
                self.sdl.display.set_mode((0, 0), self.sdl.FULLSCREEN)
                if self.large
                else self.sdl.display.set_mode((1280, 720))
            )
        else:
            self.root.attributes("-fullscreen", self.large)
        self.present()

    def events(self):
        pg = self.sdl
        if not pg:
            self.root.update()
            return
        for event in pg.event.get():
            if event.type == pg.QUIT or (
                event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE
            ):
                self.exit = True
            elif event.type == pg.KEYDOWN:
                if event.key == pg.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pg.K_f:
                    self.toggle_view()

    def present(self, deadline=None):
        if self.sdl:
            image = self.display_scene if self.large else self.panel
            surface = self.sdl.image.frombuffer(image.tobytes(), image.size, "RGB")
            if self.large:
                rect = surface.get_rect().fit(self.surface.get_rect())
                surface = self.sdl.transform.smoothscale(surface, rect.size)
                self.surface.fill("black")
            self.surface.blit(
                surface, surface.get_rect(center=self.surface.get_rect().center)
            )
            if deadline is not None:
                # Prepare pixels before the deadline. Sleep only on the SDL thread.
                time.sleep(max(0, deadline - time.perf_counter()))
            self.sdl.display.flip()
            return
        from PIL import ImageTk

        image = self.detail if self.large else self.panel
        if self.large:
            image = image.copy()
            image.thumbnail(
                (self.root.winfo_screenwidth(), self.root.winfo_screenheight()),
                Image.Resampling.LANCZOS,
            )
        if (
            hasattr(self, "photo")
            and (self.photo.width(), self.photo.height()) == image.size
        ):
            self.photo.paste(image)
            return
        self.photo = ImageTk.PhotoImage(image)
        self.label.configure(image=self.photo)

    @lru_cache(maxsize=1024)
    def caption(self, msg, f):
        # Cache the antialiased glyph mask, retaining the original typeface.
        font = self.fonts[f]
        x, y, right, bottom = font.getbbox(msg)
        mask = Image.new("L", (right - x, bottom - y))
        ImageDraw.Draw(mask).text((-x, -y), msg, font=font, fill=255)
        return x, y, mask

    def draw(self, view, mat, rgb, rows, t):
        row = rows[-1]
        native = "physical" in row
        focal = 624 if native and not row["physical"].get("objects") else 816
        physical = row.get("physical", {})
        suspended = physical.get("balance", "MARCHA") != "MARCHA"
        best = row["best"]
        scale = view.shape[1] / 960
        scene = Image.fromarray(view)
        d = ImageDraw.Draw(scene)

        def project(xy):
            points = (np.c_[xy, np.full(len(xy), 0.012)] - mat[3, :3]) @ mat[:3, :3].T
            points = points[points[:, 2] < -0.12]
            return list(
                map(
                    tuple,
                    np.rint(
                        scale
                        * (
                            [480, 270]
                            + points[:, :2] * [-focal, focal] / points[:, 2, None]
                        )
                    ).astype(int),
                )
            )

        def line(xy, col, w):
            pts = project(xy)
            if len(pts) > 1:
                d.line(pts, fill="#143243", width=round(scale * (w + 1)))
                d.line(pts, fill=col, width=round(scale * w))

        line([q["pos"] for q in rows], LIGHT, 2)
        for q in row["tracks"]:
            if np.linalg.norm(q["vel"]) < 0.07:
                continue
            for sec in np.arange(0, 2, 0.25):
                line(q["xy"] + np.array([[sec], [sec + 0.13]]) * q["vel"], "#ffcc55", 4)
        for j, path in enumerate([] if suspended else row["paths"]):
            if j != best:
                line(path, RED if row["gap"][j] < 0.045 else BLUE, 2)
        if best >= 0:
            line(row["paths"][best], MINT, 6)
        self.detail = scene
        if getattr(self.args, "cinema", False):
            if self.cinema is None:
                import imageio.v2 as io

                self.cinema = io.get_writer(
                    self.args.output + "-hd.mp4",
                    fps=self.hz,
                    codec="libx264",
                    quality=8,
                    macro_block_size=1,
                    ffmpeg_params=["-preset", "veryfast"],
                )
            self.cinema.append_data(np.asarray(scene))
        if scale > 1:
            import cv2

            scene = Image.fromarray(
                cv2.resize(np.asarray(scene), (960, 540), interpolation=cv2.INTER_AREA)
            )
        cam = Image.fromarray(rgb)
        boxes = ImageDraw.Draw(cam)
        # Give moving tracks first choice of label position in the small camera view.
        labels = []
        for q in sorted(row["tracks"], key=lambda q: -np.linalg.norm(q["vel"])):
            if not q["box"]:
                continue
            x, y, w, h = q["box"]
            speed = np.linalg.norm(q["vel"])
            color = "#ffcc55" if speed > 0.10 else MINT
            boxes.rectangle((x, y, x + w, y + h), outline=color, width=2)
            label = q["kind"] if native else f"P{q['id']}"
            if speed > 0.10:
                label += f" {speed:.2f} m/s"
            width = int(boxes.textlength(label, font=self.fonts[0])) + 7
            left = min(x, cam.width - width)
            for top in (max(0, y - 18), y + h + 1, y - 36):
                if not 0 <= top <= cam.height - 18:
                    continue
                if any(
                    abs(top - v) < 18 and left < u + w0 and u < left + width
                    for u, v, w0 in labels
                ):
                    continue
                labels.append((left, top, width))
                boxes.rectangle((left, top, left + width, top + 17), fill="#081420")
                boxes.text((left + 3, top), label, font=self.fonts[0], fill=color)
                break
        out = Image.new("RGB", (1280, 720), "#081520")
        out.paste(scene, (0, 60))
        out.paste(cam, (960, 60))
        d = ImageDraw.Draw(out)

        def text(x, y, msg, c=LIGHT, f=1):
            if self.sdl:
                dx, dy, mask = self.caption(msg, f)
                out.paste(
                    c, (x + dx, y + dy, x + dx + mask.width, y + dy + mask.height), mask
                )
            else:
                d.text((x, y), msg, font=self.fonts[f], fill=c)

        rate_label = "EN VIVO" if "sim_time" in physical else f"{self.hz} Hz"
        text(22, 17, "MICRODUCK", MINT, 2)
        text(208, 19, "ISAAC SIM   /   RTX", LIGHT)
        text(
            577,
            19,
            f"{t:05.2f} s      PLAN  {len(rows):03d}     ·     {rate_label}",
            MUTED,
        )
        if native and row["physical"].get("free") and not self.args.headless:
            if not self.presenter:
                self.arrivals.append(time.monotonic())
            stamps = tuple(self.arrivals)
            if len(stamps) > 1:
                fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
                text(410, 19, f"{fps:.1f} FPS reales", MINT, 0)
        text(977, 19, "CÁMARA  RGB-D", MINT)
        text(980, 320, "PREDICCIÓN    /    2 s")
        text(980, 358, "Giro              Margen           Coste", MUTED, 0)
        for j, rate in enumerate([] if suspended else RATES):
            gap = row["gap"][j]
            c = MINT if j == best else RED if gap < 0.045 else BLUE
            y = 387 + j * 30
            if j == best:
                d.rounded_rectangle((969, y - 4, 1269, y + 22), 5, fill="#113937")
            text(980, y, f"{rate:+.2f}", c)
            text(1061, y, f"{gap * 100:+.1f} cm", c)
            text(1186, y, "VETO" if gap < 0.045 else f"{row['cost'][j]:.3f}", c)
        if "balance" in physical:
            tilt = np.degrees(np.arccos(np.clip(physical["up"], -1, 1)))
            if suspended:
                d.rectangle((960, 300, 1279, 610), fill="#081520")
                text(980, 327, "RECUPERACIÓN  /  RL", MINT)
                text(980, 376, physical["balance"], "#ffcc55", 2)
                text(980, 423, f"Inclinación    {tilt:.1f}°")
                text(980, 457, f"Altura base    {physical['pos'][2] * 100:.1f} cm")
                text(980, 494, f"Inferencias    {physical['inferences']}")
                text(
                    980, 531, f"Caída local    {physical.get('tilt_direction', 0):.0f}°"
                )
                text(
                    980,
                    570,
                    f"Intento {1 + physical.get('retries', 0)}   ·   Marcha en pausa",
                    MUTED,
                    0,
                )
            text(
                707,
                677,
                f"Caídas {physical['falls']}   En pie {physical['rises']}",
                MINT,
                0,
            )
        for x, name, col in [
            (24, "Elegida", MINT),
            (185, "Alternativas", BLUE),
            (375, "Vetadas", RED),
            (535, "Movimiento previsto", "#ffcc55"),
            (812, "Recorrido", LIGHT),
        ]:
            d.line((x, 638, x + 30, 638), fill=col, width=4)
            text(x + 40, 628, name, col)
        text(
            25,
            677,
            "Espacio para iniciar    ·    F pantalla completa"
            if self.paused
            else "Espacio para pausar    ·    F pantalla completa    ·    Esc para salir",
            MUTED,
        )
        text(
            980,
            626,
            row.get("mode", "ESPERA")
            if best < 0
            else f"GIRO  {RATES[best]:+.2f} rad/s",
            MINT,
            2,
        )
        text(
            980,
            675,
            (
                (
                    "PhysX  /  RL alpha_stand"
                    if "balance" in physical
                    else "PhysX  /  Base libre"
                )
                if row["physical"].get("free")
                else "PhysX  /  Marcha asistida"
            )
            if native
            else "Marcha ONNX   /   MuJoCo",
            MUTED,
            0,
        )
        if self.clip:
            self.clip.append(out, t)
        elif self.args.video:
            self.writer.append_data(np.asarray(out))
            if t == (3.0 if native else 3.6):
                out.save(self.args.output + ".jpg", quality=96)
        if not self.args.headless:
            if self.presenter:
                self.presenter.submit(out, self.detail, physical)
            else:
                self.panel = out
                self.present()
                self.events()
            while self.paused and not self.exit:
                time.sleep(0.025)
                if not self.presenter:
                    self.events()
                self.arrivals.clear()
                self.start = time.monotonic() - t
            if self.start is None:
                self.start = time.monotonic()
            if "sim_time" not in physical:
                time.sleep(max(0, self.start + t - time.monotonic()))
        return not self.exit

    def close(self):
        if self.cinema:
            self.cinema.close()
        if self.clip:
            self.clip.close()
        elif self.args.video:
            self.writer.close()
        if self.sdl:
            self.presenter.close()
        elif not self.args.headless:
            self.root.destroy()
