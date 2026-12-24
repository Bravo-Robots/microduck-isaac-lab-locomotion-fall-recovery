"""Private Unix socket. Fixed-size arrays avoid sharing Python runtimes."""

import json
import os
from multiprocessing.connection import Client

import numpy as np


def connect():
    return Client(os.getenv("DUCK_SOCKET", "build/rtx/kit.sock"), family="AF_UNIX")


def capture(conn, *state):
    conn.send_bytes(json.dumps([np.asarray(x).tolist() for x in state]).encode())
    raw = conn.recv_bytes()
    return unpack(raw)


def unpack(raw):

    def read(offset, shape, dtype="u1"):
        return np.frombuffer(raw, dtype, int(np.prod(shape)), offset).reshape(shape)

    sizes = {
        w * h * 3 + 537728: (h, w, 3)
        for w, h in [(960, 540), (1440, 810), (1920, 1080)]
    }
    if len(raw) not in sizes:
        raise ValueError(f"Incomplete sensor packet: {len(raw)} bytes")
    return (
        read(0, (4, 4), "d"),
        read(128, (240, 320, 3)),
        read(230528, (240, 320), "f"),
        read(537728, sizes[len(raw)]),
    )
