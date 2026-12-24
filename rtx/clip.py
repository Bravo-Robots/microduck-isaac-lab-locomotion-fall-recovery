"""Variable-rate evidence with one frame per observation, timed by PhysX."""

import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg


class Clip:
    def __init__(self, path):
        self.temp = tempfile.TemporaryDirectory(prefix="duck-")
        self.base = Path(self.temp.name)
        self.times = []
        self.path = path

    def append(self, image, t):
        image.save(self.base / f"{len(self.times)}.jpg", quality=97, subsampling=0)
        self.times.append(t)

    def close(self):
        try:
            if not self.times:
                return
            manifest = self.base / "clip.ffconcat"
            with manifest.open("w") as f:
                print("ffconcat version 1.0", file=f)
                for i, t in enumerate(self.times):
                    print(f"file {i}.jpg\noption framerate 100", file=f)
                    if i + 1 < len(self.times):
                        print(f"duration {self.times[i + 1] - t:.4f}", file=f)
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-loglevel",
                    "error",
                    "-y",
                    "-safe",
                    "0",
                    "-i",
                    str(manifest),
                    "-fps_mode",
                    "vfr",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    self.path,
                ],
                check=True,
            )
        finally:
            self.temp.cleanup()
