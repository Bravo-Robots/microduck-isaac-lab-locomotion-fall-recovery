"""Vectorized residual PPO over a frozen ONNX stand-up policy."""

import json
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from balance import HIGH, HOME, LOW
from torch import nn


def rotate(q, v):
    u = q[..., :3]
    t = 2 * torch.cross(u, v.expand_as(u), dim=-1)
    return v + q[..., 3:] * t + torch.cross(u, t, dim=-1)


def inverse(q, v):
    return rotate(torch.cat((-q[..., :3], q[..., 3:]), -1), v)


def mlp(n, out):
    return nn.Sequential(
        nn.Linear(n, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, out)
    )


def frozen_teacher(device):
    """Batch the exact alpha_stand ONNX affine layers on the simulation device."""
    weights = {
        p.name: torch.as_tensor(onnx.numpy_helper.to_array(p).copy(), device=device)
        for p in onnx.load("third_party/policies/alpha_stand.onnx").graph.initializer
    }

    def teacher(obs):
        h = (obs - weights["obs_normalizer._mean"]) / weights["onnx::Div_24"]
        for k in (0, 2, 4, 6):
            h = F.linear(h, weights[f"mlp.{k}.weight"], weights[f"mlp.{k}.bias"])
            if k != 6:
                h = F.elu(h)
        return h

    return teacher


def run(ctx, art, feet, rig, origins, grades, args):
    device = args.device
    torch.manual_seed(args.seed)
    n = args.envs
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    def T(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    def zeros(*s):
        return torch.zeros(*s, device=device)

    order = torch.tensor(
        [int(k[1:]) - 2 for k in art.shared_metatype.dof_names], device=device
    )
    inv = order.argsort()
    links = [art.shared_metatype.link_names.index(k) for k in ("B6", "B15")]
    assert [
        int(p.split("/")[3][4:]) for p in feet[0].body_physx_view.prim_paths
    ] == list(range(n))
    ids = torch.arange(n, dtype=torch.int32, device=device)
    origin = T(origins)
    angle = T(np.radians(grades))
    normal = torch.stack((zeros(n), -angle.sin(), angle.cos()), 1)
    z = T([0, 0, 1])
    home = T(rig["home"])
    cycle = T(rig["cycle"])
    foot = T(np.stack([rig["foot6"], rig["foot15"]]))
    teacher = frozen_teacher(device)

    neutral = T(HOME)
    lower, upper = T(LOW) - home, T(HIGH) - home

    previous_foot = zeros(n)
    transfer = args.profile in ("transfer", "plant", "handoff")
    handoff = args.profile == "handoff"
    plant = args.profile == "plant"

    def reset(test, initial=None, perturb=0.0):
        nonlocal last, ref, walk, age, phase, action, spawn, history
        # The free base is written only between episodes. Side falls settle under gravity.
        previous_foot.zero_()
        spawn = ids.long() % 3 if test else torch.randint(0, 5, (n,), device=device)
        tilt = torch.where(spawn == 1, 1.52, torch.where(spawn == 2, -1.52, 0.0))
        if args.evaluate:
            # Independent initial rolls on either face of a fixed 15 degree incline.
            tilt = tilt + (torch.rand(n, device=device) - 0.5) * 0.24
        if initial is not None:
            spawn = initial
            tilt = torch.where(spawn == 1, 1.52, torch.where(spawn == 2, -1.52, 0.0))
            tilt = tilt + (torch.rand(n, device=device) - 0.5) * perturb
        half = (angle + tilt) * 0.5
        pose = torch.stack((half.sin(), zeros(n), zeros(n), half.cos()), 1)
        height = torch.where(tilt.abs() < 0.2, 0.121, 0.136)
        art.set_root_transforms(
            torch.cat((origin + height[:, None] * normal, pose), 1).contiguous(), ids
        )
        art.set_root_velocities(zeros(n, 6), ids)
        art.set_dof_positions(zeros(n, 14), ids)
        art.set_dof_velocities(zeros(n, 14), ids)
        art.set_dof_position_targets(zeros(n, 14), ids)
        for f in feet:
            f.reset()
        last, ref, action = zeros(n, 14), zeros(n, 14), zeros(n, 14)
        walk = tilt.abs() < 0.2
        age = zeros(n)
        phase = ids.long() * 0
        history = []
        for _ in range(8):
            ctx.step(render=False)

    last = ref = walk = age = phase = action = spawn = history = None

    def state():
        root = art.get_root_transforms()
        vel = art.get_root_velocities()
        q = root[:, 3:]
        pos = root[:, :3] - origin
        height = (pos * normal).sum(1)
        gravity = inverse(q, z)
        local = inverse(q, normal)
        gyro = inverse(q, vel[:, 3:])
        joints = art.get_dof_positions()[:, inv]
        rates = art.get_dof_velocities()[:, inv]
        f = torch.cat([s.data.net_forces_w for s in feet], 1)
        load = (f * normal[:, None]).sum(2).clamp_min(0)
        poses = art.get_link_transforms()[:, links]
        footvel = art.get_link_velocities()[:, links]
        axis = inverse(poses[:, :, 3:], normal[:, None])
        offset = foot[:, 0] - axis.sign() * foot[:, 1]
        point = rotate(poses[:, :, 3:], offset)
        distance = ((poses[:, :, :3] + point - origin[:, None]) * normal[:, None]).sum(
            2
        )
        speed = footvel[:, :, :3] + torch.cross(footvel[:, :, 3:], point, dim=-1)
        tangent = (
            speed - (speed * normal[:, None]).sum(2, keepdim=True) * normal[:, None]
        )
        slip = tangent.norm(dim=2) * (load > 0.15)
        phi = phase * (2 * torch.pi / len(cycle))
        obs = torch.cat(
            (
                gravity,
                local,
                gyro * 0.1,
                vel[:, :3],
                height[:, None] * 8,
                joints,
                rates * 0.04,
                action,
                load * 0.4,
                distance * 40,
                phi.sin()[:, None],
                phi.cos()[:, None],
                walk[:, None],
            ),
            1,
        ).clamp(-5, 5)
        return (
            obs,
            gravity,
            local,
            gyro,
            joints,
            rates,
            pos,
            height,
            load,
            distance,
            slip,
            vel,
        )

    if args.curriculum:
        from curriculum import train

        train(
            args,
            reset,
            state,
            ctx,
            art,
            feet,
            order,
            ids,
            angle,
            teacher,
            home,
            neutral,
            lower,
            upper,
            cycle,
        )
        return
    profile = (ids.long() // 6) % 24
    bank = (profile % 4 - 2) * 0.24
    amp = 0.35 + ((profile // 4) % 3) * 0.28
    mix = torch.where(profile < 12, 0.42, 0.90)

    def advance(a, s, record=False):
        nonlocal last, ref, walk, age, phase, action
        _, g, normal_body, gyro, joints, rates, pos, h, load, dist, slip, vel = s
        up = g[:, 2]
        aligned = normal_body[:, 2]
        stable = (up > 0.92) & (aligned > 0.94) & (h > 0.101) & (gyro.norm(dim=1) < 3)
        age = torch.where(stable, age + 1, 0.0)
        if handoff:
            catch = (
                (up > 0.92)
                & (aligned > 0.94)
                & (h > 0.099)
                & (load.sum(1) > 0.8)
                & (gyro.norm(dim=1) < 4)
            )
            walk = (walk & (up > 0.81) & (h > 0.083)) | catch
        elif plant:
            # Switch on measured load, and arrest the swing before full extension.
            catch = (
                (up > 0.92)
                & (aligned > 0.92)
                & (h > 0.099)
                & (load.sum(1) > 0.8)
                & (gyro.norm(dim=1) < 4)
            )
            walk = (walk & (up > 0.81) & (h > 0.083)) | catch
        else:
            walk = (walk & (up > 0.81) & (h > 0.083)) | (age >= 10)
        projected = 0.58 * g + 0.42 * normal_body
        if args.profile == "grid":
            projected = g + mix[:, None] * (normal_body - g)
        if transfer:
            projected = 0.1 * g + 0.9 * normal_body
        obs = torch.cat(
            (
                gyro,
                -projected,
                joints + home - neutral,
                rates,
                last,
                zeros(n, 13),
            ),
            1,
        )
        last = teacher(obs)
        last[:, [1, 10]] += 0.0297
        last[:, 2] -= 0.0565
        last[:, 11] += 0.0565
        last[walk] = 0
        desired = (last + neutral - home).clamp(lower, upper)
        blend = ((aligned - 0.874) / 0.15).clamp(0, 1) * (h > 0.085)
        ref = ref * 0.82 + 0.18 * desired * (1 - blend[:, None])
        if handoff:
            # Preserve the frozen recovery path until the soles take weight.
            ref = ref * (1 - ((aligned - 0.80) / 0.18).clamp(0, 1)[:, None])
        ref[walk] = 0
        phase = torch.where(walk, (phase + 1) % len(cycle), 0)
        stride = cycle[phase] * 0.83
        if args.profile == "grid":
            stride = cycle[phase] * amp[:, None]
            stride[:, [1, 10]] += (bank * angle)[:, None]
        if transfer:
            stride = cycle[phase] * 0.38
            stride[:, [1, 10]] -= 0.18 * angle[:, None]
        if plant:
            stride = cycle[phase] * 0.49
            stride[:, [1, 10]] += (
                -0.24 * angle + 0.22 * normal_body[:, 1] + 0.014 * gyro[:, 0]
            )[:, None]
            ref = ref * (1 - ((aligned - 0.72) / 0.25).clamp(0, 1)[:, None])
        target = torch.where(walk[:, None], stride, ref)
        filtered = 0.55 * action + 0.45 * a.clamp(-2, 2)
        scale = (
            torch.where(walk, 0.095, 0.07)
            if transfer
            else torch.where(walk, 0.16, 0.09)
        )
        if handoff:
            filtered[~walk] = 0
        cmd = (target + filtered * scale[:, None]).clamp(lower, upper)
        art.set_dof_position_targets(cmd[:, order].contiguous(), ids)
        for _ in range(4):
            ctx.step(render=False)
            for f in feet:
                f.update(0.005)
        smooth = (filtered - action).square().mean(1)
        action = filtered
        new = state()
        _, g, normal_body, gyro, _, _, pos, h, load, dist, slip, v = new
        upright = (g[:, 2] > 0.9) & (h > 0.095)
        active = (dist > 0.002) & (load < 0.15)
        support = load > 0.15
        alternating = (active & support.flip(1)).any(1)
        progress = (v[:, 0] / 0.15).clamp(-1, 1)
        reward = (
            1.5 * g[:, 2]
            + 1.5 * normal_body[:, 2]
            + (h / 0.12).clamp(0, 1)
            - 0.02 * gyro.norm(dim=1).clamp_max(20)
        )
        reward += upright * (
            1
            + 2 * progress
            + 1.4 * alternating
            - 2 * slip.sum(1).clamp_max(0.5) * 2
            - 2 * v[:, 1].abs().clamp_max(0.5)
        )
        if transfer:
            swing = active & support.flip(1)
            side = swing[:, 0].float() - swing[:, 1].float()
            change = (side * previous_foot < 0) & upright
            previous_foot.copy_(
                torch.where(upright, torch.where(side != 0, side, previous_foot), 0.0)
            )
            reward += 8 * change + upright * (
                1.5 * alternating - 4 * slip.sum(1).clamp_max(0.5)
            )
            reward += 1.5 * walk.float() - 2 * (v[:, 1].abs().clamp_max(0.5))
        reward -= 0.1 * smooth + 0.01 * a.square().mean(1)
        reward -= 5 * (pos.abs().amax(1) > 2.25)
        if record:
            history.append(
                torch.cat(
                    (pos, h[:, None], g[:, 2:3], load, dist, slip, walk[:, None]), 1
                )
            )
        return new, reward

    reset(True)
    s = state()
    actor = mlp(s[0].size(1), 14).to(device)
    critic = mlp(s[0].size(1), 1).to(device)
    nn.init.zeros_(actor[-1].weight)
    nn.init.zeros_(actor[-1].bias)
    params = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.Adam(params, lr=0.0005)
    if args.resume:
        actor.load_state_dict(
            torch.load(args.resume, map_location=device, weights_only=True)
        )
    print("OBS", s[0].shape, flush=True)
    std = 0.32
    log = []
    for update in range(args.updates):
        if update % 6 == 0:
            reset(False)
            s = state()
        buf = []
        with torch.no_grad():
            for _ in range(50):
                x = s[0]
                mu = actor(x)
                noise = torch.randn_like(mu)
                a = mu + noise * std
                s, r = advance(a, s)
                buf.append((x, a, -0.5 * noise.square().sum(1), critic(x).flatten(), r))
            x, a, old, val, rew = [torch.stack(items) for items in zip(*buf)]
            bootstrap = critic(s[0]).flatten() if update % 6 != 5 else zeros(n)
            gae = zeros(n)
            adv = torch.empty_like(rew)
            for i in reversed(range(len(buf))):
                gae = rew[i] + 0.99 * bootstrap - val[i] + 0.99 * 0.95 * gae
                adv[i] = gae
                bootstrap = val[i]
            ret = (adv + val).flatten()
            adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).flatten()
            x, a, old = x.flatten(0, 1), a.flatten(0, 1), old.flatten()
        for _ in range(4):
            for ix in torch.randperm(len(x), device=device).chunk(4):
                lp = -0.5 * ((actor(x[ix]) - a[ix]) / std).square().sum(1)
                ratio = (lp - old[ix]).exp()
                loss = -torch.minimum(
                    ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]
                ).mean()
                loss += 0.5 * (critic(x[ix]).flatten() - ret[ix]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                if transfer:
                    nn.utils.clip_grad_norm_(
                        actor.parameters(), 0.5, error_if_nonfinite=True
                    )
                    nn.utils.clip_grad_norm_(
                        critic.parameters(), 1.0, error_if_nonfinite=True
                    )
                else:
                    nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
        log.append(
            dict(
                update=update + 1,
                reward=rew.mean().item(),
                walking=walk.float().mean().item(),
                samples=(update + 1) * n * 50,
            )
        )
        print("PPO", log[-1], flush=True)
        if (update + 1) % 12 == 0 or update + 1 == args.updates:
            torch.save(actor.state_dict(), output / f"actor-{update + 1}.pt")
            (output / "training.json").write_text(json.dumps(log, indent=2))
    if args.updates == 0:
        with torch.no_grad():
            for _ in range(350):
                s, _ = advance(actor(s[0]), s, True)
        np.savez_compressed(
            output / "eval.npz",
            trace=torch.stack(history).cpu().numpy(),
            spawn=spawn.cpu().numpy(),
            grades=grades,
        )
