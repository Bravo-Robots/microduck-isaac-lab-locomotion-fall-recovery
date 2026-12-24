"""50 Hz residual control on top of the frozen landing actor."""

import json

import torch
from torch import nn


def net(outputs):
    return nn.Sequential(
        nn.Linear(57, 96),
        nn.Tanh(),
        nn.Linear(96, 64),
        nn.Tanh(),
        nn.Linear(64, outputs),
    )


def rewards(trace, action):
    """Post-action measurements. Penalize sliding even with both feet loaded."""
    loaded = trace[..., 5:7] > 0.15
    gap = trace[..., 7:9]
    slip = trace[..., 9:11]
    swing = (~loaded) & loaded.flip(-1) & (gap > 0.002)
    up = (trace[..., 3] > 0.095) & (trace[..., 4] > 0.90)
    dx = torch.diff(trace[..., 0], dim=0, prepend=trace[:1, :, 0])
    drag = (slip / 0.03).clamp_max(5).square().sum(-1)
    return torch.where(
        up,
        0.45
        + 120 * dx.clamp(-0.005, 0.005)
        + 0.35 * swing.float().sum(-1)
        - 0.045 * drag,
        -1.0,
    ) - 0.015 * action.square().mean(-1)


def gae(r, v, mask):
    """Stop the return at loss of support control or the episode horizon."""
    adv = torch.zeros_like(r)
    tail = 0.0
    next_v = 0.0
    for i in reversed(range(len(r))):
        tail = (r[i] + 0.99 * next_v - v[i] + 0.99 * 0.95 * tail) * mask[i]
        adv[i] = tail
        next_v = v[i] * mask[i]
    return adv


class StepPPO:
    def __init__(self, root, device, evaluate):
        self.root = root
        self.evaluate = evaluate
        self.actor = net(8).to(device)
        self.value = net(1).to(device)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.optimizer = torch.optim.Adam(
            [
                dict(params=self.actor.parameters(), lr=0.0003),
                dict(params=self.value.parameters(), lr=0.001),
            ]
        )
        self.history = []
        if evaluate:
            self.actor.load_state_dict(
                torch.load(root / "step.pt", map_location=device, weights_only=True)[
                    "actor"
                ]
            )

    def start(self, angle):
        self.prev = angle.new_zeros((len(angle), 8))
        self.buffer = []

    def correct(self, cmd, g, normal, gyro, q, dq, load, gap, slip, phase, h, v, ready):
        t = phase * torch.pi / 10
        x = torch.cat(
            (
                g,
                normal,
                gyro * 0.15,
                q,
                dq * 0.08,
                load * 0.25,
                gap * 80,
                slip * 10,
                t.sin()[:, None],
                t.cos()[:, None],
                h[:, None] * 8,
                v[:, :3] * 4,
                self.prev,
            ),
            1,
        ).clamp(-5, 5)
        mu = self.actor(x)
        raw = mu if self.evaluate else mu + 0.45 * torch.randn_like(mu)
        self.prev = torch.where(
            ready[:, None], 0.72 * self.prev + 0.28 * raw.tanh(), 0.0
        )
        self.buffer.append(
            (x, raw, mu, self.value(x).flatten(), ready.clone(), self.prev)
        )
        result = cmd.clone()
        result[:, [1, 2, 3, 4, 10, 11, 12, 13]] += 0.035 * self.prev
        return result

    def train(self, rollout, side, args):
        if args.refine_step:
            checkpoint = torch.load(
                self.root / "step.pt", map_location=side.device, weights_only=True
            )
            self.actor.load_state_dict(checkpoint["actor"])
            self.value.load_state_dict(checkpoint["critic"])
        for epoch in range(args.updates):
            trace = rollout(
                "chain",
                None,
                350 if args.refine_step or args.stance_ppo else 220,
                side,
                0.24,
            )
            x, a, mu, v, mask, filtered = [torch.stack(z) for z in zip(*self.buffer)]
            r = rewards(torch.as_tensor(trace, device=x.device), filtered)
            if args.refine_step or args.stance_ppo:
                # Favor actual progress with low support speed over static balance.
                t = torch.as_tensor(trace, device=x.device)
                clean = (t[:, :, 9:11].amax(-1) < 0.03) & (t[:, :, 5:7].amax(-1) > 0.15)
                dx = torch.diff(t[:, :, 0], dim=0, prepend=t[:1, :, 0])
                r += clean.float() * dx.clamp(-0.004, 0.004) * 250
                r -= 0.35 * ((t[:, :, 9:11] > 0.03).any(-1)).float()
            if args.stance_ppo:
                # Give negative-grade second-side landings extra influence.
                r *= torch.where(
                    torch.arange(len(side), device=x.device) % 4 == 3, 2.0, 1.0
                )
            adv = gae(r, v, mask)
            target = (adv + v)[mask]
            x, a, mu, adv = x[mask], a[mask], mu[mask], adv[mask]
            if len(x) < 2:
                raise RuntimeError("No usable post-landing transitions")
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            with torch.enable_grad():
                for _ in range(4):
                    for j in torch.randperm(len(x), device=x.device).split(2048):
                        delta = (a[j] - mu[j]).square() - (
                            a[j] - self.actor(x[j])
                        ).square()
                        ratio = (delta.sum(1) / (0.45**2 * 2)).exp()
                        policy = -torch.minimum(
                            ratio * adv[j], ratio.clamp(0.8, 1.2) * adv[j]
                        ).mean()
                        loss = (
                            policy
                            + 0.5
                            * (self.value(x[j]).flatten() - target[j]).square().mean()
                        )
                        self.optimizer.zero_grad()
                        loss.backward()
                        for m in (self.actor, self.value):
                            nn.utils.clip_grad_norm_(m.parameters(), 0.5)
                        self.optimizer.step()
            info = dict(
                epoch=epoch,
                transitions=len(x),
                reward=r[mask].mean().item(),
                return_mean=target.mean().item(),
            )
            self.history.append(info)
            print("STEP", info, flush=True)
            torch.save(
                dict(actor=self.actor.state_dict(), critic=self.value.state_dict()),
                self.root / "step.pt",
            )
            (self.root / "step.json").write_text(
                json.dumps(self.history, indent=2, allow_nan=False)
            )
