"""Reproducible camera checks in the actual lit USD scene, before physics starts."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf


def inspect(app, move, outside, view):
    for name, t, focus, loc in [
        ("front", 3.65, (1.02, -0.22, 0.92), (1.05, 2.1, 1.03)),
        ("profile", 3.65, (1.02, -0.22, 0.90), (-1.10, -0.32, 0.94)),
        ("runner", 12.4, (2.55, 0.29, 0.94), (2.99, -1.99, 1.03)),
        ("shoes", 12.4, (2.55, 0.29, 0.21), (3.39, 0.38, 0.27)),
    ]:
        move(t)
        outside.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*loc), Gf.Vec3d(*focus), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
        for _ in range(7):
            app.update()
        Image.fromarray(np.asarray(view.get_data())[..., :3]).save(
            Path("build/rtx") / f"{name}.png"
        )
    move(0.0)
