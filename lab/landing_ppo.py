"""One bounded residual action per physical touchdown, with a learned baseline."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def network(out):
    return nn.Sequential(
        nn.Linear(47, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, out)
    )


def archive():
    states = []
    labels = []
    for name in ("", "side", "taper"):
        folder = Path("evidence/contact") / name
        x = np.load(folder / "landing.npz")["state"]
        rows = json.loads((folder / "eval.json").read_text())["episodes"]
        for s, r in zip(x, rows, strict=True):
            if r["spawn"] and s[-1] != 0:
                states.append(s)
                labels.append(float(r["passed"]))
    return np.stack(states), np.array(labels, dtype=np.float32)


class Residual:
    def __init__(self, root, device, evaluate, focus=False):
        self.root = root
        self.evaluate = evaluate
        self.actor = network(10).to(device)
        self.critic = network(1).to(device)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.opt = torch.optim.Adam(
            [
                dict(params=self.actor.parameters(), lr=0.002),
                dict(params=self.critic.parameters(), lr=0.004),
            ]
        )
        self.scale = torch.tensor(
            [0.007, 0.006, 0.006, 0.009, 0.007, 0.009, 0.009, 3.0, 0.035, 0.035],
            device=device,
        )
        self.history = []
        if focus:
            self.scale *= 1.8
        if evaluate or focus:
            weights = torch.load(
                root / "landing.pt", map_location=device, weights_only=True
            )
            self.actor.load_state_dict(weights["actor"])
            self.critic.load_state_dict(weights["critic"])
            self.mean, self.std = weights["mean"], weights["std"]
            return
        x, y = archive()
        x = torch.tensor(x, device=device)
        y = torch.tensor(y, device=device)
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(0.03)
        # Archived outcomes train only the baseline. PPO uses fresh actions.
        with torch.enable_grad():
            for _ in range(60):
                pred = self.critic(self.features(x)).flatten()
                loss = ((pred - y).square() * torch.where(y > 0, 30.0, 1.0)).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
        print("ARCHIVE", len(y), int(y.sum()), flush=True)

    def features(self, x):
        return ((x - self.mean) / self.std).clamp(-4, 4)

    def act(self, x, base):
        self.x = self.features(x)
        mu = self.actor(self.x)
        self.raw = mu if self.evaluate else mu + self.noise
        self.logp = Normal(mu, 1.0).log_prob(self.raw).sum(1)
        p = base.clone()
        idx = [1, 2, 3, 5, 9, 10, 11, 12, 14, 15]
        p[:, idx] += self.raw.tanh() * self.scale
        return p

    def train(self, rollout, side, args):
        from report import score

        for epoch in range(args.updates):
            self.noise = torch.randn(len(side), 10, device=side.device)
            t = rollout("chain", None, 235 if args.focus_first else 215, side, 0.24)
            rows = [
                score(v, int(k), 15)
                for v, k in zip(t.transpose(1, 0, 2), side.cpu().tolist())
            ]
            rewards = []
            for r in rows:
                value = 0.5 * r["max_stable_s"] / 4
                if r["stable"]:
                    value += (
                        0.1 * min(5, r["alternations"])
                        + 5 * np.clip(r["forward_m"], -0.05, 0.09)
                        - 10 * max(0, (r["loaded_slip_m_s"] or 0.1) - 0.025)
                        + 2 * r["passed"]
                    )
                rewards.append(value)
            mask = self.valid
            x = self.x[mask]
            if len(x) < 2:
                raise RuntimeError("Too few physical landings for PPO")
            ret = torch.as_tensor(rewards, device=x.device, dtype=x.dtype)[mask]
            adv = ret - self.critic(x).flatten()
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            with torch.enable_grad():
                for _ in range(5):
                    logp = Normal(self.actor(x), 1.0).log_prob(self.raw[mask]).sum(1)
                    ratio = (logp - self.logp[mask]).exp()
                    policy = -torch.minimum(
                        adv * ratio, adv * ratio.clamp(0.8, 1.2)
                    ).mean()
                    loss = (
                        policy + 0.5 * (self.critic(x).flatten() - ret).square().mean()
                    )
                    self.opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()) + list(self.critic.parameters()),
                        1.0,
                    )
                    self.opt.step()
            info = dict(
                epoch=epoch,
                landings=len(x),
                reward=ret.mean().item(),
                stable=[sum(r["stable"] for r in rows[i::4]) for i in range(4)],
                passed=[sum(r["passed"] for r in rows[i::4]) for i in range(4)],
            )
            self.history.append(info)
            print("LAND", info, flush=True)
            torch.save(
                dict(
                    actor=self.actor.state_dict(),
                    critic=self.critic.state_dict(),
                    mean=self.mean,
                    std=self.std,
                ),
                self.root / "landing.pt",
            )
            (self.root / "history.json").write_text(json.dumps(self.history, indent=2))
