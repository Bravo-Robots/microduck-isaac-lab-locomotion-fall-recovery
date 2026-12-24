"""One SDL owner, bounded queue. Never hold up camera control to pace a flip."""

import threading
import time
from collections import deque


class Presenter:
    def __init__(self, screen):
        self.screen = screen
        self.queue = deque(maxlen=3)
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, panel, scene, info):
        if self.error:
            raise RuntimeError("SDL presenter failed") from self.error
        self.queue.append((panel, scene, info))

    def run(self):
        s = self.screen
        pg = s.sdl
        try:
            pg.display.init()
            s.surface = pg.display.set_mode((1280, 720))
            pg.display.set_caption("MicroDuck  /  Isaac Sim RTX")
            deadline = None
            while not self.stop.is_set() or self.queue:
                if hasattr(s, "panel"):
                    s.events()
                if s.exit:
                    break
                now = time.perf_counter()
                if deadline is None and self.queue:
                    deadline = now + (0 if s.paused else 0.055)
                if self.queue and now >= deadline - 0.006:
                    s.panel, s.display_scene, info = self.queue.popleft()
                    s.present(deadline)
                    s.arrivals.append(time.monotonic())
                    info["present_s"] = time.perf_counter() - s.epoch
                    # Rebase after a long stall instead of a burst of late flips.
                    deadline = max(deadline + 1 / 30.3, time.perf_counter() + 0.028)
                else:
                    time.sleep(0.001)
        except Exception as exc:
            self.error = exc
            s.exit = True
        finally:
            pg.display.quit()

    def close(self):
        self.stop.set()
        self.thread.join()
        if self.error:
            raise RuntimeError("SDL presenter failed") from self.error
