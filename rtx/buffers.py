"""Two alternating RGB-D slots. The client can request only one frame ahead."""

import mmap
import os
from pathlib import Path

import numpy as np


class Frames:
    def __init__(self, writer=False):
        self.size = 537728 + 3 * (1920 * 1080 if os.getenv("DUCK_HD") else 960 * 540)
        path = Path(os.environ["DUCK_SOCKET"]).with_suffix(".frames")
        with path.open("w+b" if writer else "rb") as f:
            if writer:
                f.truncate(2 * self.size)
            self.data = mmap.mmap(
                f.fileno(),
                2 * self.size,
                access=mmap.ACCESS_WRITE if writer else mmap.ACCESS_READ,
            )
        self.index = 0

    def write(self, mat, rgb, depth, scene):
        i = self.index
        self.index = 1 - i
        offset = self.size * i
        for array in (np.asarray(mat, dtype="d"), rgb, depth, scene):
            np.ndarray(array.shape, array.dtype, buffer=self.data, offset=offset)[:] = (
                array
            )
            offset += array.nbytes
        if offset != (i + 1) * self.size:
            raise ValueError("Unexpected frame size")
        return bytes([i])

    def read(self, packet):
        if packet not in (b"\0", b"\1"):
            raise ValueError("Invalid frame index")
        offset = packet[0] * self.size
        return memoryview(self.data)[offset : offset + self.size]
