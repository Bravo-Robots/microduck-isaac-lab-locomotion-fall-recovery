"""Architectural detail and baked skylight for the real-time court."""

import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def parquet(im, lighting):
    w, h = im.size
    rng = np.random.default_rng(42)
    # Anisotropic maple grain with local warping and occasional dark pores.
    y, x = np.mgrid[:h, :w].astype("f")
    warp = 2 * np.sin(x * 0.021 + y * 0.033) + 1.4 * np.sin(x * 0.012 - y * 0.078)
    grain = (
        4 * np.sin(y * 0.95 + warp)
        + 3 * np.sin(y * 2.7 + warp)
        + rng.normal(0, 2, (h, w)).astype("f")
    )
    a = np.asarray(im, dtype="f") + grain[..., None]
    shade = Image.new("L", im.size, 0)
    draw = ImageDraw.Draw(shade)
    for i in range(-4, 16):
        for j in range(3):
            u = i * 314 + 110 * j
            v = 175 + j * 362
            draw.polygon(
                [(u, v), (u + 277, v), (u + 375, v + 333), (u + 98, v + 333)],
                fill=210 - 45 * j,
            )
    light = np.asarray(shade.filter(ImageFilter.GaussianBlur(12)), dtype="f") / 255
    a *= ((0.84 + light * 0.37) if lighting == "day" else (0.76 + light * 0.53))[
        ..., None
    ]
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


def furnish(asset, item, world, lighting):
    steel = ".23 .27 .29"
    dark = ".034 .055 .071"
    white = ".93 .93 .89"
    ET.SubElement(asset, "material", name="opal", emission=".68", specular=".2")
    for s in (-1, 1):
        for z in [1.04, 1.66, 2.4]:
            item(f"mullion{s}_{z}", (2, s * 2.87, z), (3.48, 0.018, 0.018), steel)
        for i in range(8):
            x = -1.24 + i * 0.94
            item(f"beam{s}_{i}", (x, s * 2.83, 1.96), (0.032, 0.035, 1.14), steel)
            item(
                f"led{s}_{i}",
                (x, s * 1.14, 2.82),
                (0.36, 0.036, 0.012),
                white,
                material="opal",
            )
        for j in range(4):
            item(
                f"edge{s}_{j}",
                (2, s * (1.60 + 0.28 * j), 0.15 * (j + 1)),
                (3.2, 0.009, 0.009),
                ".48 .51 .50",
            )
        for i in range(5):
            x = -0.94 + 1.54 * i
            for k in range(2):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"rail{s}_{i}_{k}",
                    type="capsule",
                    size=".011",
                    fromto=f"{x} {s * 1.72} {0.43 + k * 0.13} {x} {s * 2.65} {0.94 + k * 0.13}",
                    rgba=steel + " 1",
                    contype="0",
                    conaffinity="0",
                    group="1",
                )
            for j in (0, 3):
                item(
                    f"pipe{s}_{i}_{j}",
                    (x, s * (1.72 + 0.31 * j), 0.35 + 0.16 * j),
                    (0.012, 0.012, 0.22),
                    steel,
                )
    # Open skylight above the court keeps the directional key light unobstructed.
    for i in range(8):
        item(f"truss{i}", (-1.24 + i * 0.94, 0, 2.94), (0.046, 3, 0.07), steel)
    for j, x in enumerate((-1.15, 5.15)):
        sign = 1 if j == 0 else -1
        for i in range(24):
            item(
                f"slat{j}_{i}",
                (x, -2.875 + i * 0.25, 1.68),
                (0.012, 0.106, 0.76),
                ".35 .23 .14",
            )
        item(f"board{j}", (x + 0.035 * sign, 0, 1.32), (0.03, 0.52, 0.32), white)
        item(f"border{j}", (x + 0.072 * sign, 0, 1.32), (0.01, 0.48, 0.28), dark)
        item(f"glass{j}", (x + 0.09 * sign, 0, 1.32), (0.01, 0.46, 0.26), ".51 .63 .66")
        for i in range(20):
            t = np.array([i, i + 1]) * np.pi / 10
            a = x + sign * (0.26 + 0.151 * np.cos(t))
            b = 0.151 * np.sin(t)
            ET.SubElement(
                world,
                "geom",
                name=f"rim{j}_{i}",
                type="capsule",
                size=".009",
                fromto=f"{a[0]} {b[0]} 1.16 {a[1]} {b[1]} 1.16",
                rgba=".93 .21 .04 1",
                contype="0",
                conaffinity="0",
                group="1",
            )
    if lighting == "late":
        world.findall("light")[0].attrib.update(
            dir="-.63 .52 -1", diffuse=".70 .46 .26"
        )
        world.findall("light")[1].attrib.update(diffuse=".16 .23 .38")
