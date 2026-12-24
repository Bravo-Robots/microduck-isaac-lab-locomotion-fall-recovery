"""Replot the recorded evaluation without launching Kit or retraining."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle(
        "MicroDuck    /    Isaac Lab     ·     15°", fontsize=19, weight="bold"
    )
    for col, trial in enumerate(("original", "transfer")):
        ax = axes[0, col]
        for suffix, color, label in (
            ("-base", "#657787", "Sin PPO"),
            ("", "#027766", "Con PPO"),
        ):
            data = np.load(folder / f"{trial}{suffix}.npz")
            trace = data["trace"][:, data["spawn"] != 0]
            valid = np.logical_and.accumulate(
                (np.abs(trace[:, :, :2]) < 2.25).all(2), axis=0
            )
            up = (
                (trace[:, :, 3] > 0.095)
                & (trace[:, :, 4] > 0.90)
                & (trace[:, :, 11] > 0.5)
                & valid
            )
            ax.plot(
                (1 + np.arange(len(up))) / 50,
                up.sum(1),
                label=label,
                color=color,
                lw=1.6,
            )
        ax.set(
            title=(
                "Zancada inicial"
                if not col
                else "Zancada corta y transferencia de peso"
            ),
            xlabel="Tiempo (s)",
            ylabel="Erguidos de 64 inicios laterales",
        )
        ax.legend(frameon=False)
        ax.set_ylim(bottom=0)
        ax = axes[1, col]
        log = json.loads((folder / f"{trial}-training.json").read_text())
        reward = np.array([r["reward"] for r in log]).reshape(-1, 6).mean(1)
        ax.plot(
            6 * np.arange(1, len(reward) + 1), reward, color="#27589a", marker="o", ms=4
        )
        ax.set(
            xlabel="Actualización PPO",
            ylabel="Recompensa media por paso",
            title="Entrenamiento · bloques de 6 actualizaciones",
        )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path("evidence/ppo"))
