"""Episodic curriculum for free-base MicroDuck. No root writes during rollouts."""

import json
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def train(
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
):
    n = len(ids)
    short = args.short_stride
    root = Path(args.output)
    root.mkdir(exist_ok=True, parents=True)
    device = angle.device

    def T(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    groups = ids.long() % 4
    side = groups // 2 + 1

    stance = args.stage == "stance"
    residual = None
    step = None
    if args.stage == "step" or args.stance_ppo:
        from step_ppo import StepPPO

        step = StepPPO(root, device, args.evaluate)
    if stance or args.stage in ("landing", "step"):
        from landing_ppo import Residual

        residual = Residual(
            root, device, args.evaluate or stance or step is not None, args.focus_first
        )

    def rollout(stage, w, steps, initial, jitter, save=False):
        tune = w if stance else None
        if stance:
            from compliance import anticipate, damp
            from sampling import profiles
        if stance:
            w = None
        reset(False, initial, jitter)
        if step:
            step.start(angle)
        last = T(np.zeros((n, 14)))
        ref = last.clone()
        ready = initial == 0
        count = ids.long() * 0
        facing = torch.ones_like(angle)
        sync = (
            args.stage in ("contact", "landing", "step", "stance") and stage == "chain"
        )
        if sync:
            from contact import PlantarClock

            params = (
                w
                if w is not None
                else T(
                    json.loads((root / "contact.json").read_text())["weights"]
                ).expand(n, -1)
            )
            w = None
            clock = PlantarClock(angle)
            landing = torch.zeros((n, 47), device=device)
            phases = []
        if stage == "chain":
            reverse = None
            if args.stage == "reverse" and w is not None:
                reverse = w
                w = None
            elif (root / "reverse.json").exists():
                reverse = T(
                    json.loads((root / "reverse.json").read_text())["weights"]
                ).expand(n, -1)
            # Use the measured side of the fall, never its commanded magnitude.
            observed = (state()[2][:, 1] < -0.6).long()
            branch = 2 * observed + (angle < 0).long()
            selected = {key: value[:4][branch] for key, value in trained.items()}
            join = w if w is not None else selected.get("join")
            if residual:
                mirror = (observed == 0) & (angle > 0)
                if stance:
                    mirror = observed == 0
                    if tune is None:
                        stored = json.loads((root / "stance.json").read_text())[
                            "weights"
                        ]
                        tune = T(
                            profiles(stored)
                            if any(len(row) >= 38 for row in stored)
                            else stored
                        )[branch]
                sign = torch.where(mirror, -1.0, 1.0)
                swap = [9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4]
                flip = T([-1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, -1, -1])

                def reflect(x):
                    return torch.where(mirror[:, None], x[:, swap] * flip, x)

                join = torch.where(mirror[:, None], trained["join"][3], join)
                if stance:
                    join = trained["join"][2 + ((angle * sign) < 0).long()].clone()
                    join[:, 5:7] += tune[:, :2]
                    if tune.shape[1] > 16:
                        join[:, [0, 1, 2, 3, 4, 7]] += tune[:, 16:22]
                        join[:, 1].clamp_(0.06, 0.35)
                base = params

        log = []
        previous_target = torch.zeros_like(ref)
        adaptive = stance and tune.shape[1] >= 38
        orientations = []
        frames = []
        for i in range(steps + 1):
            _, g, normal_body, gyro, q, dq, pos, h, load, gap, slip, v = state()
            if i:
                if save:
                    orientations.append(art.get_root_transforms()[:, 3:].clone())
                    if args.evaluate:
                        frames.append(art.get_link_transforms().clone())
                log.append(
                    torch.cat(
                        (pos, h[:, None], g[:, 2:], load, gap, slip, ready[:, None]), 1
                    )
                )
            if i == steps:
                break
            if stage in ("rise", "chain"):
                r = (
                    w
                    if stage == "rise"
                    else (selected["rise"] if join is None else join[:, :8])
                )
                mix, gain, brake, bank, pitch, hold, offset, delay = r.unbind(1)
                catch = (
                    (g[:, 2] > 0.90)
                    & (normal_body[:, 2] > 0.92)
                    & (h > 0.099)
                    & (load.sum(1) > 0.55)
                    & (gyro.norm(dim=1) < 5)
                )
                if stage == "chain":
                    lost = ready & ((g[:, 2] < 0.76) | (h < 0.075))
                    ready = ready & ~lost
                    count = torch.where(lost, 0, count)
                if stage == "chain":
                    quat = art.get_root_transforms()[:, 3:]
                    heading = 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
                    facing = torch.where(catch & ~ready, heading.sign(), facing)
                if sync:
                    touchdown = catch & ~ready
                    if save or residual:
                        sample = torch.cat(
                            (
                                pos,
                                quat,
                                art.get_root_velocities(),
                                q,
                                dq,
                                load,
                                gyro,
                                angle[:, None],
                            ),
                            1,
                        )
                        landing = torch.where(
                            (touchdown & (landing[:, -1] == 0))[:, None],
                            sample,
                            landing,
                        )
                        if residual:
                            params = residual.act(landing, base)
                            if stance:
                                params[
                                    :, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
                                ] += tune[:, 2:16]
                                params[:, 12:14].clamp_(2, 32)
                            residual.valid = landing[:, -1] != 0
                ready |= catch
                obs = torch.cat(
                    (
                        gyro,
                        -g - mix[:, None] * (normal_body - g),
                        q + home - neutral,
                        dq,
                        last,
                        last[:, :13] * 0,
                    ),
                    1,
                )
                if residual:
                    obs[:, [0, 2, 4]] *= sign[:, None]
                    obs[:, 6:20] = reflect(q) + home - neutral
                    obs[:, 20:34] = reflect(dq)
                last = teacher(obs)
                last[:, [1, 10]] += bank[:, None]
                last[:, 2] += pitch
                last[:, 11] -= pitch
                desired = (last + neutral - home).clamp(lower, upper)
                if residual:
                    desired = reflect(desired)
                blend = ((normal_body[:, 2] - brake) / 0.16).clamp(0, 1) * (h > 0.085)
                ref = (
                    ref * (1 - gain[:, None]) + desired * (gain * (1 - blend))[:, None]
                )
                ref = torch.where((i >= delay)[:, None], ref, 0.0)
                stand = torch.zeros_like(ref)
                stand[:, [1, 10]] = (hold * angle)[:, None]
                stand[:, 2] = offset
                stand[:, 11] = -offset
                cmd = torch.where(ready[:, None], stand, ref)
            if stage != "rise":
                p = w if stage != "chain" else selected["walk"]
                gait = command(p, count, cycle, angle, normal_body, gyro, stage, load)
                if stage == "chain":
                    if join is not None:
                        wait, ramp = join[:, 8], join[:, 9]
                        # The robot often turns through 180 degrees in the roll.
                        # Transform lateral grade and travel direction at touchdown.
                        direction = (angle * facing < 0).long()
                        p = trained["walk"][:4][direction].clone()
                        p[:, 10:] *= facing[:, None]
                        if reverse is not None:
                            p = torch.where(
                                ((facing < 0) & (angle < 0))[:, None], reverse, p
                            )
                        ticks = (count - wait.long()).clamp_min(0)
                        if sync:
                            use = (initial != 0) & (facing < 0) & (angle < 0) & ready
                            if residual:
                                use = (initial != 0) & ready
                            p = torch.where(use[:, None], params[:, :12], p)
                            if params.shape[1] == 18:
                                # Transition from launch to a shorter sustained stride.
                                blend = ((count.float() - 120) / 35).clamp(0, 1)
                                scale = 1 + blend * (params[:, 16] - 1)
                                p[:, 10:12] *= torch.where(use, scale, 1.0)[:, None]
                                p[:, 1] += torch.where(use, blend * params[:, 17], 0.0)
                            if stance and tune.shape[1] >= 30:
                                # Keep the initial capture intact. Blend to cruise before fatigue.
                                alpha = ((count.float() - 90) / 40).clamp(0, 1)
                                alpha = torch.where(
                                    branch == 2,
                                    ((count.float() - 18) / 18).clamp(0, 1),
                                    alpha,
                                )
                                p[:, [0, 1, 2, 3, 4, 5, 9]] += (
                                    alpha[:, None]
                                    * tune[:, [22, 23, 24, 25, 26, 27, 29]]
                                )
                                p[:, 10:12] *= (1 + alpha * tune[:, 28]).clamp(
                                    0.15, 1.5
                                )[:, None]
                            wait = torch.where(use, params[:, 12], wait)
                            ramp = torch.where(use, params[:, 13], ramp)
                            support = (
                                torch.where(mirror[:, None], load.flip(1), load)
                                if residual
                                else load
                            )
                            clock_params = params
                            if adaptive:
                                risk = ((slip.amax(1) - 0.015) / 0.06).clamp(0, 1)
                                clock_params = params.clone()
                                clock_params[:, 14] -= tune[:, 33] * risk
                                p[:, 10:12] *= (1 - tune[:, 34] * risk)[:, None]
                                p[:, 5] += tune[:, 35] * risk
                                p[:, 7] += tune[:, 36]
                                p[:, 8] += tune[:, 37]
                            phase = clock.advance(
                                support, clock_params, ready, count, wait
                            )
                            ticks = torch.where(use, phase, ticks.float())
                            if save:
                                phases.append(
                                    torch.stack((phase, clock.rate, use.float()), 1)
                                )
                        gait = command(
                            p,
                            ticks,
                            cycle,
                            angle * facing * sign if residual else angle * facing,
                            normal_body * torch.stack((sign.abs(), sign, sign.abs()), 1)
                            if residual
                            else normal_body,
                            gyro * torch.stack((sign, sign.abs(), sign), 1)
                            if residual
                            else gyro,
                            stage,
                            load,
                        )
                        if residual:
                            gait = reflect(gait)
                        cmd = torch.lerp(
                            cmd, gait, ((count - wait) / ramp).clamp(0, 1)[:, None]
                        )
                    else:
                        cmd = torch.lerp(
                            cmd, gait, ((count - 15) / 20).clamp(0, 1)[:, None]
                        )
                    cmd = torch.where(
                        ((initial == 0) & ready)[:, None],
                        command(p, count, cycle, angle, normal_body, gyro, stage, load),
                        cmd,
                    )
                else:
                    cmd = gait
            if step:
                cmd = step.correct(
                    cmd,
                    g,
                    normal_body,
                    gyro,
                    q,
                    dq,
                    load,
                    gap,
                    slip,
                    phase,
                    h,
                    v,
                    ready & (observed.bool() & (angle < 0)) if args.hybrid else ready,
                )
            if adaptive:
                if tune.shape[1] == 46:
                    cmd = anticipate(
                        cmd, q, normal_body, gyro, gap, count, ready, tune[:, 38:]
                    )
                cmd = damp(cmd, previous_target, count, ready, load, slip, tune[:, 30:])
                previous_target = cmd.clamp(lower, upper)
            count += ready.long()
            art.set_dof_position_targets(
                cmd.clamp(lower, upper)[:, order].contiguous(), ids
            )
            for _ in range(4):
                ctx.step(render=False)
                for f in feet:
                    f.update(0.005)
        trace = torch.stack(log).cpu().numpy()
        if step and save:
            np.savez_compressed(
                root / "corrections.npz",
                radians=torch.stack([z[-1] for z in step.buffer]).cpu().numpy() * 0.035,
            )
        if sync and save:
            np.savez_compressed(
                root / "landing.npz",
                state=landing.cpu().numpy(),
                clock=torch.stack(phases).cpu().numpy(),
            )
        if frames:
            from report import score as check

            examples = []
            labels = initial.cpu().numpy()
            rows = [check(t, k, 15) for t, k in zip(trace.transpose(1, 0, 2), labels)]
            # Keep one example per signed slope for the stance benchmark.
            categories = labels if residual else labels.astype(bool)
            if stance:
                categories = 2 * (labels - 1) + (angle.cpu().numpy() < 0)
            for category in (
                range(4) if stance else ((1, 2) if residual else (True, False))
            ):
                subset = np.flatnonzero(categories == category).tolist()
                if not subset:
                    continue
                examples.append(
                    max(
                        subset,
                        key=lambda i: (
                            rows[i]["passed"],
                            rows[i].get("alternations", 0),
                            rows[i]["max_stable_s"],
                        ),
                    )
                )
            link_ids = [
                art.shared_metatype.link_names.index(f"B{k}") for k in range(1, 16)
            ]
            bodies = torch.stack(frames)[:, examples][:, :, link_ids].cpu().numpy()
            bodies[:, :, :, :3] -= bodies[:, :, 0:1, :3] - trace[:, examples, None, :3]
            np.savez_compressed(root / "examples.npz", bodies=bodies, indices=examples)
        if save:
            np.savez_compressed(
                root / (stage + ".npz"),
                trace=trace,
                orientation=torch.stack(orientations).cpu().numpy(),
                spawn=initial.cpu().numpy(),
                grades=angle.rad2deg().cpu().numpy(),
            )
        return trace

    trained = {}
    for name in ("rise", "shift", "walk", "join"):
        path = root / (name + ".json")
        if path.exists():
            trained[name] = T(json.loads(path.read_text())["weights"])[groups]
    if args.evaluate:
        initial = side * 0 + 2 if args.landing_only else ids.long() % 3
        if (residual or args.both_sides) and not args.landing_only:
            initial = side
        if args.focus_first:
            initial = side * 0 + 1
        if args.paired_grades:
            initial = 1 + (angle < 0).long()
        rollout("chain", None, 350, initial, 0.24, True)
        (root / "chain.npz").replace(root / "eval.npz")
        return
    if stance:
        if step:
            step.train(rollout, side, args)
            return
        from stance import cadence, downhill, endurance, fit, polish, screen, settle

        if args.playoff:
            from population import playoff

            playoff(rollout, side, root, args)
            return
        if args.population:
            from population import optimize

            optimize(rollout, side, root, args)
            return
        if args.cadence:
            cadence(rollout, side, root, args)
            return

        if args.settle:
            settle(rollout, side, root, args)
            return

        if args.polish:
            polish(rollout, side, root, args)
            return

        if args.downhill:
            downhill(rollout, side, root, args)
            return

        if args.endurance:
            endurance(rollout, side, root, args)
            return

        (screen if args.screen_stance else fit)(rollout, side, root, args)
        return
    if step:
        step.train(rollout, side, args)
        return
    if residual:
        residual.train(rollout, side * 0 + 1 if args.focus_first else side, args)
        return
    if args.stage == "contact":
        from contact import fit

        fit(rollout, side, root, T, args)
        return
    if args.stage == "reverse":
        optimize_backwards(rollout, trained, side, root, T, args)
        return
    if args.stage == "join":
        refine(rollout, trained, side, groups, root, T, args)
        return
    for stage in ("rise", "shift", "walk", "chain"):
        if args.stage not in (stage, "all"):
            continue
        if stage == "chain":
            rollout(stage, None, 350, side, 0.24, True)
            continue
        if stage == "rise":
            mu = T([0.65, 0.18, 0.84, 0.025, -0.04, -0.15, 0.0, 10.0]).repeat(4, 1)
            sigma = T([0.37, 0.07, 0.10, 0.045, 0.06, 0.22, 0.05, 8.0])
            lo = T([-0.2, 0.05, 0.53, -0.12, -0.18, -0.8, -0.13, 0])
            hi = T([1.3, 0.42, 0.99, 0.15, 0.15, 0.5, 0.13, 32])
        else:
            mu, sigma, lo, hi = prior(stage, trained, T, short)
        start = sigma.clone()
        best = T([-1e6] * 4)
        chosen = mu.clone()
        history = []
        for generation in range(args.updates):
            w = (mu[groups] + torch.randn(n, len(start), device=device) * sigma).clamp(
                lo, hi
            )
            w[:4] = chosen
            initial = side if stage == "rise" else side * 0
            trace = rollout(
                stage,
                w,
                180 if stage == "rise" else 160,
                initial,
                0.08 if stage == "rise" else 0.03,
            )
            score, stats = fitness(trace, stage, short)
            scores = T(score).view(-1, 4)
            top, index = scores.topk(max(3, n // 40), dim=0)
            elite = w.view(-1, 4, len(start))[index, torch.arange(4, device=device)]
            improve = top[0] > best
            chosen[improve] = elite[0, improve]
            best = torch.maximum(best, top[0])
            mu = elite.mean(0)
            sigma = 0.4 * sigma + 0.6 * elite.std(0).mean(0).clamp_min(start * 0.09)
            history.append(dict(generation=generation, best=best.tolist(), **stats))
            print(stage, history[-1], flush=True)
            (root / (stage + ".json")).write_text(
                json.dumps(dict(weights=chosen.tolist(), history=history), indent=2)
            )
        trained[stage] = chosen[groups]
        rollout(
            stage, trained[stage], 200, initial, 0.12 if stage == "rise" else 0.04, True
        )


def fitness(t, stage, short):
    up = (t[:, :, 3] > 0.095) & (t[:, :, 4] > 0.90) & (t[:, :, 11] > 0.5)
    y = t[:, :, 1]
    if stage == "rise":
        stable = up[-40:].all(0)
        score = (
            up.mean(0) * 4
            + 3 * stable
            + up[-1]
            - np.minimum(abs(y[-1]), 2) * 0.4
            + t[-1, :, 4] * 0.2
        )
        return score, dict(stable=int(stable.sum()), caught=int(up.any(0).sum()))
    return gait_score(t, up, stage, short)


def prior(stage, trained, T, short):
    mu = T([-0.18, 0.0, 0.0, 0.015, 0.01, 0.47, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).repeat(
        4, 1
    )
    sigma = T(
        [0.20, 0.04, 0.04, 0.06, 0.06, 0.21, 0.045, 0.009, 0.16, 0.09, 0.04, 0.04]
    )
    if stage == "walk":
        # Mirror lateral asymmetry for the opposite slope. Start with the
        # most reliable transfer and introduce a small sagittal oscillation.
        mu = trained["shift"][3].repeat(4, 1)
        mu[::2, 9] *= -1
        mu[:, 10] = 0.030 if short else -0.025
        mu[:, 11] = 0.0
        sigma *= 0.19
        sigma[10] = 0.038 if short else 0.076
        sigma[11] = 0.017 if short else 0.077
    lo = T(
        [
            -0.78,
            -0.18,
            -0.16,
            -0.22,
            -0.22,
            -0.35,
            -0.18,
            -0.06,
            -0.6,
            -0.14,
            -0.18,
            -0.16,
        ]
    )
    hi = T([0.78, 0.18, 0.16, 0.22, 0.22, 0.95, 0.18, 0.06, 0.6, 0.14, 0.24, 0.16])
    return mu, sigma, lo, hi


def command(p, count, cycle, angle, normal_body, gyro, stage, load):
    """Sole pitch compensation and hip sway with roll feedback over a full stride."""
    bank, lean, ankle, s, c, flex, spread, damp, feedback, bias, step, phase = p.unbind(
        1
    )
    t = count * torch.pi / 10
    a = t.sin()
    b = t.cos()
    q = torch.zeros_like(cycle[count.long() % 16])
    roll = (
        bank * angle + s * a + c * b + damp * gyro[:, 0] + feedback * normal_body[:, 1]
    )
    q[:, 1] = roll + spread
    q[:, 10] = roll - spread
    for sign, k in ((1, 2), (-1, 11)):
        lift = (sign * a).clamp_min(0) * (flex + sign * bias)
        swing = (step * b + phase * a) * sign if stage != "shift" else 0
        q[:, k] = sign * (lean + lift * 0.5 + swing)
        q[:, k + 1] = sign * lift
        q[:, k + 2] = sign * (ankle + lift * 0.5 - swing)
    return q * ((count + 1) / 12).clamp_max(1)[:, None]


def gait_score(t, up, stage, short=False):
    loaded = t[:, :, 5:7] > 0.15
    raised = (t[:, :, 7:9] > 0.002) & ~loaded & loaded[:, :, ::-1]
    both = raised[1:] & raised[:-1]
    side = both[:, :, 0].astype(int) - both[:, :, 1].astype(int)
    last = np.zeros(len(up[0]))
    changes = last.copy()
    valid = up.cumprod(0)
    for i, leg in enumerate(side):
        changes += (last * leg < 0) * valid[i + 1]
        last = np.where(leg, leg, last)
    n = valid.sum(0)
    disp = t[np.maximum(n - 1, 0), np.arange(len(n)), :2] - t[0, :, :2]
    slip = (t[:, :, 9:11] * valid[:, :, None]).sum((0, 2)) / np.maximum(
        1, (loaded * valid[:, :, None]).sum((0, 2))
    )
    # Dense credit for unloading both feet, before clean swings emerge.
    force = t[:, :, 5:7]
    share = force / np.maximum(force.sum(2, keepdims=True), 0.15)
    unload = (
        (np.maximum(0.5 - share, 0) * loaded[:, :, ::-1] * valid[:, :, None])
        .mean(0)
        .min(1)
    )
    lift = (
        (np.clip(t[:, :, 7:9] / 0.003, 0, 1) * loaded[:, :, ::-1] * valid[:, :, None])
        .mean(0)
        .min(1)
    )
    score = (
        30 * unload
        + 45 * lift
        + n / len(up) * 5
        + np.minimum(changes, 14) * 0.55
        - 18 * slip
        - 3 * np.abs(disp[:, 1])
    )
    score += (
        np.clip(disp[:, 0], -0.15, 0.20) * (45 if short else 130)
        if stage == "walk"
        else -2 * np.abs(disp[:, 0])
    )
    score += 2 * (n == len(up))
    ok = (n == len(up)) & (changes >= 3) & (slip < 0.03)
    if stage == "walk":
        ok &= disp[:, 0] > 0.06
    score += 10 * ok
    return score, dict(
        stable=int((n == len(up)).sum()),
        alternating=int((changes >= 3).sum()),
        passed=int(ok.sum()),
        max_changes=int(changes.max()),
        best_forward=float(disp[(n == len(up)) & (changes >= 3), 0].max(initial=0)),
    )


def refine(rollout, trained, side, groups, root, T, args):
    """One high-level Gaussian action per fall. PPO clips its likelihood ratio."""
    baseline = trained["rise"][:4].clone()
    baseline[0] = baseline[3]
    center = torch.cat((baseline, T([[22.0, 12.0]] * 4)), 1)
    scale = T([0.07, 0.025, 0.04, 0.018, 0.024, 0.15, 0.035, 3.0, 12.0, 6.0])
    lower = T([0.0, 0.04, 0.55, -0.14, -0.18, -0.8, -0.14, 0, 0, 2])
    upper = T([1.3, 0.42, 0.99, 0.14, 0.18, 0.75, 0.14, 30, 50, 35])
    mean = torch.nn.Parameter(torch.zeros_like(center))
    optimizer = torch.optim.Adam([mean], lr=0.075)
    best = T([-1e6] * 4)
    chosen = center.clone()
    log = []
    for epoch in range(args.updates):
        mu = mean.detach().clone()[groups]
        noise = torch.randn_like(mu)
        raw = mu + noise
        policy = (center[groups] + scale * raw).clamp(lower, upper)
        policy[:4] = chosen
        trace = rollout("chain", policy, 240, side, 0.16)
        upright = (
            (trace[:, :, 3] > 0.095) & (trace[:, :, 4] > 0.90) & (trace[:, :, 11] > 0.5)
        )
        longest = np.zeros(len(groups))
        streak = longest.copy()
        for ok in upright:
            streak = (streak + 1) * ok
            longest = np.maximum(longest, streak)
        score = T(
            5 * upright.mean(0)
            + longest / 30
            + 4 * upright[-1]
            - np.minimum(abs(trace[-1, :, 1]), 2) * 0.2
        )
        scores = score.reshape(-1, 4)
        top, idx = scores.max(0)
        improve = top > best
        chosen[improve] = policy.view(-1, 4, 10)[
            idx, torch.arange(4, device=groups.device)
        ][improve]
        best = torch.maximum(best, top)
        adv = ((scores[1:] - scores[1:].mean(0)) / (scores[1:].std(0) + 1e-5)).flatten()
        with torch.enable_grad():
            for _ in range(4):
                ratio = (
                    0.5
                    * (noise[4:].square() - (raw[4:] - mean[groups[4:]]).square()).sum(
                        1
                    )
                ).exp()
                loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        log.append(
            dict(epoch=epoch, stable=int((longest >= 151).sum()), best=best.tolist())
        )
        print("JOIN", log[-1], flush=True)
        (root / "join.json").write_text(
            json.dumps(
                dict(
                    weights=chosen.tolist(),
                    mean=(center + scale * mean.detach()).tolist(),
                    history=log,
                ),
                indent=2,
            )
        )


def optimize_backwards(rollout, trained, side, root, T, args):
    """Refine the return direction after a roll turns the chassis around."""
    mean = trained["walk"][0].clone()
    mean[10:] *= -1
    std = T(
        [
            0.05,
            0.03,
            0.026,
            0.014,
            0.014,
            0.03,
            0.014,
            0.003,
            0.055,
            0.022,
            0.021,
            0.022,
        ]
    )
    previous = root / "reverse.json"
    if previous.exists():
        mean = T(json.loads(previous.read_text())["weights"])
        std *= 0.32
    best = -1e6
    choice = mean.clone()
    log = []
    from report import score as check

    for i in range(args.updates):
        w = mean + std * torch.randn((len(side), len(mean)), device=mean.device)
        w[1:12:2] = choice
        trace = rollout("chain", w, 325, side * 0 + 2, 0.16)
        scores = []
        passed = 0
        for j in range(1, len(side), 2):
            t = trace[:, j]
            r = check(t, 2, -15)
            valid = (t[:, 3] > 0.095) & (t[:, 4] > 0.90) & (t[:, 11] > 0.5)
            if not valid.any():
                continue
            k = valid.argmax()
            u = t[k : k + 151]
            sc, stats = gait_score(u[:, None], valid[k : k + 151, None], "walk")
            val = (
                float(sc[0])
                + r["max_stable_s"] * 4
                + 100 * r["passed"]
                + 8 * valid[-1]
                + 400 * min(0.08, r.get("forward_m", 0))
                - 350 * max(0, (r.get("loaded_slip_m_s") or 0) - 0.03)
            )
            passed += int(r["passed"])
            scores.append((val, j))
        scores.sort(reverse=True)
        if scores and scores[0][0] > best:
            best, j = scores[0]
            choice = w[j].clone()
        elite = w[[j for _, j in scores[:6]]]
        if len(elite) > 1:
            mean = 0.6 * elite.mean(0) + 0.4 * choice
            std = 0.8 * std + 0.2 * elite.std(0)
        log.append(dict(iteration=i, passed=passed, best=best))
        print("BACK", log[-1], flush=True)
        (root / "reverse.json").write_text(
            json.dumps(dict(weights=choice.tolist(), history=log), indent=2)
        )
