"""Generate one metric court for both collision geometry and rendering."""

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .control import robot
from .scene import SCENE
from .venue import furnish, parquet

GOAL = np.array([3.65, 0.0])
RADIUS = 0.105
POSTS = np.array(
    [[0.91, -0.085], [1.92, 0.26], [2.92, -0.18], [1.68, -0.93], [2.92, 0.98]]
)
LIMIT = 1.35


def timber(path, lighting):
    rng = np.random.default_rng(16)
    a = np.empty((1536, 3072, 3), dtype=np.uint8)
    for y in range(0, 1536, 48):
        for x in range(-512 + (y // 48 % 3) * 170, 3072, 512):
            lo = max(x, 0)
            hi = min(x + 512, 3072)
            if hi <= lo:
                continue
            base = np.array([206, 158, 103]) + rng.normal(0, 8)
            grain = rng.normal(0, 5, (48, 1, 1)) + rng.normal(0, 3, (48, hi - lo, 1))
            a[y : y + 48, lo:hi] = np.clip(grain + base, 0, 255)
            a[y, lo:hi] = [138, 95, 58]
            a[y : y + 48, lo] = [149, 107, 73]
    im = Image.fromarray(a)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, 3071, 1535), outline="#135766", width=70)
    draw.rectangle((85, 85, 2986, 1450), outline="ivory", width=8)
    draw.ellipse((1180, 412, 1892, 1124), outline="ivory", width=8)
    draw.line((1536, 85, 1536, 1450), fill="ivory", width=7)
    for x in [85, 2986]:
        draw.ellipse((x - 470, 298, x + 470, 1238), outline="ivory", width=8)
    parquet(im, lighting).save(path)


def arena(posts=POSTS, lighting="day", moving=False):
    root = ET.parse(SCENE).getroot()
    root.find("include").set("file", str(SCENE.parent / "robot_groundcontact.xml"))
    ET.SubElement(root, "compiler", meshdir=str(SCENE.parent / "assets"))
    vis = root.find("visual")
    vis.find("headlight").attrib.update(
        ambient=".19 .2 .23", diffuse=".22 .22 .22", specular=".1 .1 .1"
    )
    vis.find("global").attrib.update(offwidth="1440", offheight="900")
    ET.SubElement(vis, "quality", shadowsize="2048", offsamples="2")
    ET.SubElement(vis, "map", znear=".002")
    world = root.find("worldbody")
    world.remove(world.find("light"))
    world.find("geom").set("pos", "2 0 0")
    asset = root.find("asset")
    mat = asset.find("material")
    mat.attrib.update(
        texrepeat=".1666667 .3333333", reflectance=".14", specular=".26", shininess=".5"
    )

    def item(name, pos, size, color, kind="box", physical=False, **attrs):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type=kind,
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size)),
            rgba=color + " 1",
            contype=str(int(physical)),
            conaffinity=str(int(physical)),
            group="1",
            **attrs,
        )

    teal = ".025 .32 .36"
    navy = ".045 .095 .14"
    orange = ".97 .23 .045"
    cream = ".96 .94 .86"
    for i, (x, y) in enumerate(posts):
        first = len(world)
        item(f"pad{i}", (x, y, 0.18), (RADIUS, 0.18), orange, "cylinder", True)
        for k, z in enumerate([0.027, 0.255, 0.305]):
            item(
                f"band{i}_{k}",
                (x, y, z),
                (0.106, 0.011),
                cream if k else navy,
                "cylinder",
            )
        item(f"cap{i}", (x, y, 0.362), (0.099, 0.004), navy, "cylinder")
        if moving:
            # Kinematic bodies participate in MuJoCo collision detection.
            body = ET.Element("body", name=f"moving{i}", mocap="true", pos=f"{x} {y} 0")
            for geom in list(world)[first:]:
                world.remove(geom)
                geom.set("pos", "0 0 " + geom.get("pos").split()[-1])
                body.append(geom)
            world.append(body)
    item("finish", (*GOAL, 0.001), (0.21, 0.001), teal, "cylinder")
    item("finish_inner", (*GOAL, 0.003), (0.16, 0.001), cream, "cylinder")
    item("finish_center", (*GOAL, 0.005), (0.11, 0.001), teal, "cylinder")
    for side in (-1, 1):
        for j in range(4):
            y = side * (1.74 + 0.28 * j)
            item(
                f"step{side}_{j}",
                (2, y, 0.075 * (j + 1)),
                (3.2, 0.14, 0.075 * (j + 1)),
                navy,
            )
            for i in range(19):
                x = -0.88 + 0.32 * i
                c = orange if i % 7 == 3 else teal
                item(
                    f"seat{side}_{j}_{i}",
                    (x, y, 0.15 * (j + 1) + 0.018),
                    (0.142, 0.116, 0.018),
                    c,
                )
                item(
                    f"back{side}_{j}_{i}",
                    (x, y + side * 0.105, 0.15 * (j + 1) + 0.109),
                    (0.142, 0.014, 0.1),
                    c,
                )
        item(f"wall{side}", (2, side * 3, 1.6), (3.8, 0.05, 1.6), navy)
        for i in range(15):
            item(
                f"panel{side}_{i}",
                (-1.32 + 0.47 * i, side * 2.92, 1.72),
                (0.218, 0.02, 0.69),
                ".74 .85 .94",
                material="opal",
            )
    for side, x in enumerate([-1.3, 5.3]):
        item(f"end{side}", (x, 0, 1.5), (0.04, 3, 1.5), navy)
        for j in range(12):
            item(
                f"padwall{side}_{j}",
                (x + (0.07 if not side else -0.07), -2.75 + j * 0.5, 0.41),
                (0.024, 0.244, 0.41),
                teal if j % 4 else orange,
            )
    ET.SubElement(
        world,
        "light",
        pos="1 -1 4",
        dir=".25 .28 -1",
        directional="true",
        diffuse=".52 .49 .42",
        specular=".28 .28 .25",
    )
    ET.SubElement(
        world,
        "light",
        pos="3 1 4",
        dir="-.25 -.3 -1",
        directional="true",
        castshadow="false",
        diffuse=".21 .25 .29",
    )
    furnish(asset, item, world, lighting)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "court.xml"
        timber(path.with_suffix(".png"), lighting)
        tex = asset.find("texture[@name='groundplane']")
        tex.attrib.clear()
        tex.attrib.update(
            name="groundplane", type="2d", file=str(path.with_suffix(".png"))
        )
        ET.ElementTree(root).write(path)
        return robot(path)
