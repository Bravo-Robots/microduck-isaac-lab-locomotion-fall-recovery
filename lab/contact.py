"""Fit a plantar phase controller directly on live post-fall PhysX states."""

import json

import numpy as np
import torch

if __package__:
    from .report import score
else:
    from report import score


class PlantarClock:
    def __init__(self, angle):
        self.phase = torch.zeros_like(angle)
        self.share = torch.zeros_like(angle)

    def advance(self, load, p, ready, count, wait):
        # A positive swing lifts the left foot. Speed up with right support,
        # slow down with ipsilateral load, and freeze in flight.
        total = load.sum(1)
        balance = (load[:, 1] - load[:, 0]) / total.clamp_min(0.15)
        self.share = torch.where(
            count == 0, balance, 0.65 * self.share + 0.35 * balance
        )
        wish = torch.where((self.phase % 20) < 10, 1.0, -1.0)
        self.rate = (p[:, 14] + p[:, 15] * wish * self.share).clamp(0.45, 1.45)
        active = ready & (count > wait) & (total > 0.15)
        self.rate = torch.where(active, self.rate, 0.0)
        self.phase = torch.where(ready, self.phase + self.rate, 0.0)
        return self.phase.clone()


def fit(rollout, side, root, T, args):
    base = json.loads((root / "reverse.json").read_text())["weights"]
    mean = T(base + [19.0, 14.0, 1.0, 0.10])
    sigma = T(
        [
            0.018,
            0.012,
            0.008,
            0.007,
            0.006,
            0.014,
            0.006,
            0.001,
            0.02,
            0.012,
            0.016,
            0.018,
            5.0,
            4.0,
            0.045,
            0.055,
        ]
    )
    warm = root / "warm.json"
    if warm.exists():
        mean = T(json.loads(warm.read_text())["weights"])
        sigma *= 0.48
    if args.sustain:
        if len(mean) != 16 or not warm.exists():
            raise ValueError("Sustained training needs a 16-parameter warm.json")
        mean = torch.cat((mean, T([0.55, 0.0])))
        sigma = torch.cat((sigma, T([0.16, 0.014])))
    floor = sigma * 0.20
    best = -1e6
    winner = mean.clone()
    history = []
    for epoch in range(args.updates):
        w = mean + sigma * torch.randn((len(side), len(mean)), device=mean.device)
        w[:, 12:16].clamp_(min=0.04)
        w[:, 12:14].clamp_(4, 32)
        if w.shape[1] == 18:
            w[:, 16].clamp_(0.35, 1.0)
        w[:12] = winner
        x = rollout(
            "chain",
            w,
            350 if warm.exists() else 210,
            side * 0 + 2,
            0.24 if warm.exists() else 0.16,
        )
        rows = [score(t, 2, -15) for t in x.transpose(1, 0, 2)]
        values = []
        for r in rows:
            val = 7 * r["max_stable_s"]
            if r["stable"]:
                val += (
                    min(r["forward_m"], 0.075) * 480
                    + min(4, r["alternations"]) * 3
                    - 650 * max(0, (r["loaded_slip_m_s"] or 0.1) - 0.027)
                    + 100 * r["passed"]
                )
            if warm.exists() and r["stable"]:
                val += min(r["alternations"], 12) * 1.5 + 4 * r["max_stable_s"]
            values.append(val)
        rank = np.argsort(values)[::-1].copy()
        if values[rank[0]] > best:
            best = values[rank[0]]
            winner = w[rank[0]].clone()
        elite = w[rank[:8]]
        mean = 0.6 * elite.mean(0) + 0.4 * winner
        sigma = (0.7 * sigma + 0.3 * elite.std(0)).maximum(floor)
        history.append(
            dict(
                epoch=epoch,
                stable=sum(r["stable"] for r in rows),
                passed=sum(r["passed"] for r in rows),
                best=best,
                top=rows[rank[0]],
            )
        )
        print("CONTACT", history[-1], flush=True)
        (root / "contact.json").write_text(
            json.dumps(dict(weights=winner.tolist(), history=history), indent=2)
        )
