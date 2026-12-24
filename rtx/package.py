"""Bundle the static USD preview without transient Kit render products."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def package():
    base = Path("build/rtx").resolve()
    src = (base / "gym.usda").read_text()
    stage = src[: src.index('def "Render"')] + src[src.index('def "Gym"') :]
    stage = stage.replace(str(base / "maple.png"), "./maple.png")
    with ZipFile(base / "MicroDuck-RTX.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr("gym.usda", stage)
        z.write(base / "maple.png", "maple.png")


if __name__ == "__main__":
    package()
