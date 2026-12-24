"""Generate the signed-slope comparison from the two audit files."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(path):
    previous, result = [
        json.loads((p / "support.json").read_text()) for p in (path / "baseline", path)
    ]
    groups = list(result["groups"])
    n = sum(g["total"] for g in result["groups"].values())
    navy = "#10283b"
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(left=0.23, right=0.91, bottom=0.18, top=0.75)
    fig.text(
        0.055,
        0.90,
        "MicroDuck   /   Recuperación y marcha a 15°",
        color=navy,
        weight="bold",
        size=21,
    )
    fig.text(
        0.055,
        0.831,
        f"{n:,} caídas por política  ·  7 s por intento  ·  Pendiente transversal".replace(
            ",", " "
        ),
        color="#49627a",
        size=12,
    )
    y = np.arange(4)
    for shift, record, color, label in (
        (-0.17, previous, "#8499af", "Referencia"),
        (0.17, result, "#007c70", "Ajuste por costado"),
    ):
        vals = [record["groups"][k] for k in groups]
        width = [100 * r["passed"] / r["total"] for r in vals]
        bars = ax.barh(y + shift, width, height=0.29, color=color, label=label)
        ax.bar_label(
            bars,
            labels=[
                f"{v:.1f} %   ({r['passed']})".replace(".", ",")
                for v, r in zip(width, vals)
            ],
            padding=6,
            color=navy,
            fontsize=10,
        )
    ax.set_yticks(
        y, [f"Costado {k[0]}    {k[2:]}°" for k in groups], fontsize=12, color=navy
    )
    ax.invert_yaxis()
    ax.set_xlim(0, max(10, max(width) * 1.3))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce6ea")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.legend(loc="lower right", frameon=False)
    fig.text(
        0.055,
        0.047,
        "Éxitos completos por grupo. Entre paréntesis se indica el número de intentos superados.",
        color="#49627a",
        size=11,
    )
    fig.savefig(path / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    plot(Path(sys.argv[1]))
