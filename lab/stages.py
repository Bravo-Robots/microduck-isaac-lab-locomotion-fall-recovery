"""Recompute isolated curriculum checks directly from the saved rollouts."""

import json
from pathlib import Path

import numpy as np

if __package__:
    from .report import score
else:
    from report import score


def audit(folder):
    results = {}
    for name in ("rise", "shift", "short", "walk"):
        archive = np.load(folder / f"{name}.npz")
        x = archive["trace"]
        if not np.isfinite(x).all():
            raise ValueError(f"{name} contains invalid samples")
        rows = [
            score(t, s, g)
            for t, s, g in zip(
                x.transpose(1, 0, 2), archive["spawn"], archive["grades"], strict=True
            )
        ]
        stable = (x[:, :, 3] > 0.095) & (x[:, :, 4] > 0.90) & (x[:, :, 11] > 0.5)
        results[name] = dict(
            total=len(rows),
            stable_last_40=int(stable[-40:].all(0).sum()),
            stable_3s=sum(r["stable"] for r in rows),
            alternating=sum(
                r.get("alternations", 0) >= 3 and r.get("loaded_slip_m_s", 1) < 0.03
                for r in rows
            ),
            walking=sum(r["passed"] for r in rows),
        )
    return results


if __name__ == "__main__":
    folder = Path("evidence/curriculum")
    result = audit(folder)
    (folder / "stages.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
