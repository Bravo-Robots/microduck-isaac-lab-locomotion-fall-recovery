"""Generate a seamless 6.4 m square atlas from a CC0 maple scan."""

from pathlib import Path

import numpy as np
from PIL import Image


def build():
    source = np.asarray(Image.open("native/materials/maple.jpg").convert("RGB"))
    rng = np.random.default_rng(42)
    out = np.empty((4096, 4096, 3), np.uint8)
    for row in range(80):
        a, b = round(row * 51.2), round((row + 1) * 51.2)
        start = int(rng.integers(4096))
        origin = start
        for col in range(5):
            n = int(rng.integers(500, 960)) if col < 4 else 4096 - (start - origin)
            x, y = rng.integers([0, 0], [2048 - n, 1990])
            sample = source[y : y + b - a, x : x + n].astype("f")
            if col % 2:
                sample = sample[:, ::-1]
            sample = (sample - 205) * 1.25 + [203, 173, 136] + rng.normal(0, 7)
            sample[0] *= 0.82
            sample[:, 0] *= 0.78
            out[a:b, np.arange(start, start + n) % 4096] = sample.clip(0, 255)
            start += n
    Path("build/rtx").mkdir(exist_ok=True, parents=True)
    Image.fromarray(out).save("build/rtx/boards.jpg", quality=96)


if __name__ == "__main__":
    build()
