"""One outstanding snapshot request, no backlog of render jobs or controls."""

import os
import socket
import struct
import time
from multiprocessing.connection import Client, Listener


def produce(advance, sample, contacts):
    with (
        Listener(os.environ["DUCK_DYNAMICS"], family="AF_UNIX") as listener,
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as controls,
        listener.accept() as con,
    ):
        try:
            controls.bind(os.environ["DUCK_DYNAMICS"] + ".cmd")
            controls.setblocking(False)
            advance(0, 0, 0)
            if con.recv() is None:
                return
            con.send((0, sample()))
            contacts.clear()
            step = 0
            command = con.recv()
            deadline = time.monotonic()
            speed = rate = 0.0
            while command is not None:
                last = time.monotonic()
                deadline = max(last - 0.02, deadline)
                while True:
                    deadline += 0.02
                    step += 2
                    # Commands arrive independently of the observer frame requests.
                    while True:
                        try:
                            speed, rate = struct.unpack("!dd", controls.recv(16))
                        except BlockingIOError:
                            break
                    advance(step, speed, rate)
                    if step == 2:
                        con.send((step, sample()))
                        contacts.clear()
                        time.sleep(max(0, deadline - time.monotonic()))
                        continue
                    if (
                        con.poll(max(0, deadline - time.monotonic()))
                        or time.monotonic() - last > 0.25
                    ):
                        break
                command = con.recv()
                if command is not None:
                    con.send((step, sample()))
                    contacts.clear()
                    time.sleep(max(0, deadline - time.monotonic()))
        except (BrokenPipeError, EOFError, ConnectionResetError):
            return


def connect():
    for _ in range(600):
        try:
            return Client(os.environ["DUCK_DYNAMICS"], family="AF_UNIX")
        except (ConnectionRefusedError, FileNotFoundError):
            time.sleep(0.05)
    raise RuntimeError("PhysX worker unavailable. See build/rtx/dynamics.log")
