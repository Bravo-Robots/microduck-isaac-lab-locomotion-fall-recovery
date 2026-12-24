"""Cross-entropy search over corrections to the two landing configurations."""

import json

import numpy as np
import torch


def quality(t):
    up = (t[:, :, 3] > 0.095) & (t[:, :, 4] > 0.90) & (t[:, :, 11] > 0.5)
    loaded = t[:, :, 5:7] > 0.15
    raised = (t[:, :, 7:9] > 0.002) & ~loaded & loaded[:, :, ::-1] & up[:, :, None]
    steps = np.minimum((raised[1:] & raised[:-1]).sum(0), 16).min(1)
    slip = t[:, :, 9:11].sum(2)
    progress = (
        np.diff(t[:, :, 0], axis=0).clip(-0.004, 0.004) * (up[1:] & up[:-1])
    ).sum(0)
    return (
        up.sum(0) * 0.05
        + up[-15:].all(0) * 6
        + steps * 0.25
        + progress * 36
        - (np.minimum(slip, 0.2) * up).sum(0) * 0.28
    )


def fit(rollout, side, root, args):
    device = side.device
    sigma = torch.tensor(
        [
            0.15,
            0.048,
            0.12,
            0.052,
            0.045,
            0.02,
            0.02,
            0.025,
            0.02,
            0.10,
            0.045,
            0.023,
            0.025,
            4.0,
            5.0,
            0.04,
        ],
        device=device,
    ).repeat(4, 1)
    if args.robust_stance:
        sigma *= 0.14
        sigma = torch.cat(
            [
                sigma,
                torch.tensor(
                    [0.075, 0.018, 0.037, 0.016, 0.018, 2.0], device=device
                ).repeat(4, 1),
            ],
            1,
        )
    else:
        sigma[[0, 3]] *= 0.23
    floor = sigma * 0.13
    mu = torch.zeros_like(sigma)
    stride = (root / "seed.json").exists()
    if stride:
        mu = torch.tensor(
            json.loads((root / "seed.json").read_text())["weights"], device=device
        )
        sigma *= 0.25
        sigma[:, 5:7] = 0.01
        sigma[:, 7] = 0.03
        sigma[:, 10] = 0.034
        floor = sigma * 0.16
    chosen = mu.clone()
    log = []
    for epoch in range(args.updates):
        repeats = 4 if args.robust_stance else 1
        w = (
            mu
            + torch.randn(len(side) // (4 * repeats), 4, len(mu[0]), device=device)
            * sigma
        )
        w[:3] = chosen
        w[3] = 0
        horizon = (
            (90 if epoch < 7 else 180)
            if args.robust_stance
            else (110 if epoch < 4 else 200)
        )
        if stride:
            horizon = 220
            w[3:7] = mu
        t = rollout("chain", w.flatten(0, 1).repeat(repeats, 1), horizon, side, 0.24)
        scores = torch.as_tensor(quality(t), device=device).view(-1, 4)
        if stride:
            from report import score

            bonus = []
            for j, u in enumerate(t.transpose(1, 0, 2)):
                r = score(u, 1 + j % 4 // 2, 15 * (-1) ** j)
                val = 0.0
                if r["stable"]:
                    val = (
                        10
                        + min(6, r["alternations"]) * 3
                        + min(0.07, r["forward_m"]) * 130
                        - 500 * max(0, (r["loaded_slip_m_s"] or 0.1) - 0.023)
                        + 60 * r["passed"]
                    )
                bonus.append(val)
            scores += torch.tensor(bonus, device=device).view(-1, 4)
        scores = scores.view(repeats, -1, 4).mean(0)
        top, idx = scores.topk(4 if args.robust_stance else 6, dim=0)
        elite = w[idx, torch.arange(4, device=device)]
        chosen = elite[0].clone()
        mu = 0.7 * elite.mean(0) + 0.3 * chosen
        sigma = (0.5 * sigma + 0.5 * elite.std(0)).maximum(floor)
        up = (t[:, :, 3] > 0.095) & (t[:, :, 4] > 0.90) & (t[:, :, 11] > 0.5)
        row = dict(
            epoch=epoch,
            top=top[0].tolist(),
            held=up[-30:].all(0).reshape(-1, 4).sum(0).tolist(),
            weights=chosen.tolist(),
        )
        log.append(row)
        print("STANCE", epoch, row["held"], row["top"], flush=True)
        (root / "stance.json").write_text(
            json.dumps(dict(weights=chosen.tolist(), history=log), indent=2)
        )


def screen(rollout, side, root, args):
    """Select per measured fall and grade. Never inspect final test outcomes."""
    from report import score

    candidates = [np.zeros((4, 22))]
    names = ["origin"]
    search = "settle" if (root / "settle.json").exists() else "polish"
    if (root / f"{search}.json").exists():
        candidates = [
            np.array(json.loads((root / "start.json").read_text())["weights"])
        ]
        names = ["start"]
        for row in json.loads((root / f"{search}.json").read_text())["history"]:
            if search == "settle" and row["epoch"] < 6:
                continue
            candidates.append(np.array(row["weights"]))
            names.append(f"{search}-{row['epoch']}")
    else:
        for key in ("posture", "repeat", "stride"):
            path = root / f"{key}.json"
            for record in json.loads(path.read_text())["history"]:
                w = np.array(record["weights"])
                candidates.append(np.pad(w, ((0, 0), (0, 22 - w.shape[1]))))
                names.append(f"{key}-{record['epoch']}")
    pool = torch.tensor(np.stack(candidates), device=side.device, dtype=torch.float32)
    active = np.tile(np.arange(len(pool))[:, None], (1, 4))
    rounds = []
    for epoch in range(3):
        assignments = active[np.arange(len(side) // 4) % len(active)]
        weights = pool[
            torch.as_tensor(assignments, device=side.device),
            torch.arange(4, device=side.device),
        ]
        t = rollout("chain", weights.flatten(0, 1), 350, side, 0.24)
        stats = np.zeros((len(pool), 4, 4))
        for i, u in enumerate(t.transpose(1, 0, 2)):
            g = i % 4
            row = score(u, 1 + g // 2, 15 * (-1) ** g)
            stats[assignments[i // 4, g], g] += [
                1,
                row["passed"],
                row["stable"],
                row["max_stable_s"],
            ]
        merit = (
            100 * stats[:, :, 1] + 4 * stats[:, :, 2] + stats[:, :, 3]
        ) / np.maximum(1, stats[:, :, 0])
        merit[stats[:, :, 0] == 0] = -1
        limits = [4, 2, 1] if names[0] == "start" else [8, 3, 1]
        active = np.argsort(-merit, axis=0)[: limits[epoch]]
        rounds.append(dict(counts=stats.tolist(), selected=active.tolist()))
        print("SCREEN", epoch, active[0], stats[active[0], np.arange(4)], flush=True)
        selected = pool[active[0], torch.arange(4)].tolist()
        (root / "stance.json").write_text(
            json.dumps(dict(weights=selected, names=names, rounds=rounds), indent=2)
        )


def endurance(rollout, side, root, args):
    """Fit the sustained stride with full seven-second episodes and replicated trials."""
    from report import score

    device = side.device
    fixed = torch.tensor(
        json.loads((root / "start.json").read_text())["weights"], device=device
    )
    mu = torch.zeros((4, 8), device=device)
    sigma = torch.tensor(
        [0.08, 0.025, 0.02, 0.025, 0.022, 0.035, 0.23, 0.09], device=device
    ).repeat(4, 1)
    floor = 0.24 * sigma
    log = []
    for epoch in range(args.updates):
        samples = mu + torch.randn(len(side) // 16, 4, 8, device=device) * sigma
        samples[0] = 0
        samples[1] = mu
        w = torch.cat([fixed.expand(len(samples), -1, -1), samples], 2)
        t = rollout("chain", w.flatten(0, 1).repeat(4, 1), 350, side, 0.24)
        scores = []
        passed = np.zeros(4, dtype=int)
        for i, u in enumerate(t.transpose(1, 0, 2)):
            row = score(u, 1 + i % 4 // 2, 15 * (-1) ** i)
            val = row["max_stable_s"]
            if row["stable"]:
                val += (
                    2 * max(0, row["max_stable_s"] - 3)
                    + min(5, row["alternations"])
                    + min(0.07, row["forward_m"]) * 80
                    - 250 * max(0, (row["loaded_slip_m_s"] or 0.1) - 0.027)
                    + 40 * row["passed"]
                )
            passed[i % 4] += row["passed"]
            scores.append(val)
        v = torch.tensor(scores, device=device).view(4, -1, 4).mean(0)
        _, idx = v.topk(4, dim=0)
        elite = samples[idx, torch.arange(4, device=device)]
        mu = 0.55 * elite.mean(0) + 0.45 * elite[0]
        sigma = (0.6 * sigma + 0.4 * elite.std(0)).maximum(floor)
        best = torch.cat((fixed, elite[0]), 1)
        log.append(dict(epoch=epoch, passed=passed.tolist(), weights=best.tolist()))
        print("ENDURE", epoch, passed, flush=True)
        (root / "stance.json").write_text(
            json.dumps(dict(weights=best.tolist(), history=log), indent=2)
        )


def downhill(rollout, side, root, args):
    """Search sagittal braking and stride after a repeatable downhill roll."""
    from report import score

    device = side.device
    fixed = torch.tensor(
        json.loads((root / "start.json").read_text())["weights"], device=device
    )
    group = 3 if args.second_side else 1
    spawn = 2 if args.second_side else 1
    mu = fixed[group].clone()
    if args.second_side:
        mu[22:] = 0
    else:
        mu[:16] = fixed[2, :16]
    sigma = torch.tensor(
        [
            0.15,
            0.095,
            0.15,
            0.083,
            0.087,
            0.024,
            0.021,
            0.055,
            0.03,
            0.1,
            0.09,
            0.04,
            0.04,
            5,
            6,
            0.05,
        ],
        device=device,
    )
    if args.second_side:
        sigma *= 0.44
    floor = 0.12 * sigma
    log = []
    for epoch in range(args.updates):
        w = mu.repeat(len(side), 1)
        w[:, :16] += torch.randn(len(side), 16, device=device) * sigma
        w[0] = mu
        horizon = 90 if epoch < 5 else (140 if epoch < 8 else 240)
        if args.second_side:
            horizon = 135 if epoch < 3 else (220 if epoch < 7 else 350)
        t = rollout("chain", w, horizon, side * 0 + spawn, 0.24)
        scores = quality(t)
        if horizon > 151:
            for j, u in enumerate(t.transpose(1, 0, 2)):
                r = score(u, spawn, -15)
                if r["stable"]:
                    scores[j] += (
                        20
                        + 3 * min(5, r["alternations"])
                        + 100 * min(0.07, r["forward_m"])
                        - 300 * max(0, (r["loaded_slip_m_s"] or 0.1) - 0.027)
                        + 60 * r["passed"]
                    )
        order = np.argsort(scores)[::-1].copy()
        elite = w[order[:10], :16]
        mu[:16] = 0.65 * elite.mean(0) + 0.35 * elite[0]
        sigma = (0.4 * sigma + 0.6 * elite.std(0)).maximum(floor)
        fixed[group] = w[order[0]]
        up = (t[:, :, 3] > 0.095) & (t[:, :, 4] > 0.90) & (t[:, :, 11] > 0.5)
        log.append(
            dict(
                epoch=epoch,
                held=int(up[-30:].all(0).sum()),
                score=float(scores.max()),
                weights=fixed.tolist(),
            )
        )
        print("DOWN", epoch, log[-1]["held"], scores.max(), flush=True)
        (root / "stance.json").write_text(
            json.dumps(dict(weights=fixed.tolist(), history=log), indent=2)
        )


def polish(rollout, side, root, args):
    """Repeated paired search around the existing four experts, using complete runs."""
    from report import score

    device = side.device
    fixed = torch.tensor(
        json.loads((root / "start.json").read_text())["weights"], device=device
    )
    mu = fixed.clone()
    best = mu.clone()
    sigma = torch.tensor(
        [
            0.03,
            0.009,
            0.023,
            0.009,
            0.007,
            0.006,
            0.007,
            0.015,
            0.006,
            0.022,
            0.023,
            0.008,
            0.008,
            1.0,
            1.0,
            0.017,
        ]
        + [0.0] * 6
        + [0.03, 0.012, 0.01, 0.01, 0.009, 0.013, 0.09, 0.028],
        device=device,
    ).repeat(4, 1)
    floor = 0.25 * sigma
    log = []
    for epoch in range(args.updates):
        samples = mu + torch.randn(len(side) // 16, 4, 30, device=device) * sigma
        samples[0] = fixed
        samples[1] = mu
        if epoch:
            samples[2] = best
        t = rollout("chain", samples.flatten(0, 1).repeat(4, 1), 350, side, 0.24)
        scores = []
        passed = np.zeros(4, dtype=int)
        for i, u in enumerate(t.transpose(1, 0, 2)):
            row = score(u, 1 + i % 4 // 2, 15 * (-1) ** i)
            val = row["max_stable_s"]
            if row["stable"]:
                speed = row["loaded_slip_m_s"]
                val += (
                    min(5, row["alternations"])
                    + min(0.07, row["forward_m"]) * 80
                    - 400 * max(0, (speed if speed is not None else 0.1) - 0.022)
                    + 55 * row["passed"]
                )
            passed[i % 4] += row["passed"]
            scores.append(val)
        v = torch.tensor(scores, device=device).view(4, -1, 4).mean(0)
        _, idx = v.topk(5, dim=0)
        elite = samples[idx, torch.arange(4, device=device)]
        mu = 0.65 * elite.mean(0) + 0.35 * elite[0]
        sigma = (0.5 * sigma + 0.5 * elite.std(0)).maximum(floor)
        best = elite[0].clone()
        log.append(dict(epoch=epoch, passed=passed.tolist(), weights=best.tolist()))
        print("POLISH", epoch, passed, flush=True)
        (root / "stance.json").write_text(
            json.dumps(dict(weights=best.tolist(), history=log), indent=2)
        )


def settle(rollout, side, root, args):
    """Focus on the two uphill fall configurations, preserving the opposite pair."""
    from report import score

    device = side.device
    fixed = torch.tensor(
        json.loads((root / "start.json").read_text())["weights"], device=device
    )
    mu = fixed[[0, 3]].clone()
    sigma = torch.tensor(
        [
            0.045,
            0.016,
            0.018,
            0.01,
            0.01,
            0.008,
            0.01,
            0.018,
            0.01,
            0.018,
            0.03,
            0.008,
            0.008,
            1.0,
            2.0,
            0.018,
            0.045,
            0.009,
            0.025,
            0.009,
            0.012,
            4.0,
            0.02,
            0.009,
            0.009,
            0.009,
            0.009,
            0.012,
            0.08,
            0.04,
        ],
        device=device,
    ).repeat(2, 1)
    if args.second_side:
        sigma *= 0.44
    floor = 0.12 * sigma
    log = []
    for epoch in range(args.updates):
        samples = mu + torch.randn(len(side) // 8, 2, 30, device=device) * sigma
        samples[0] = fixed[[0, 3]]
        samples[1] = mu
        if epoch >= 6:
            # Lock the learned roll and refine only progression and support.
            samples[:, :, 16:22] = mu[:, 16:22]
        horizon = 105 if epoch < 6 else (225 if epoch < 10 else 350)
        t = rollout(
            "chain",
            samples.flatten(0, 1).repeat(4, 1),
            horizon,
            1 + torch.arange(len(side), device=device) % 2,
            0.24,
        )
        scores = quality(t)
        passed = [0, 0]
        if horizon > 151:
            for j, u in enumerate(t.transpose(1, 0, 2)):
                r = score(u, 1 + j % 2, 15 * (-1) ** j)
                passed[j % 2] += r["passed"]
                if r["stable"]:
                    scores[j] += (
                        min(0.07, r["forward_m"]) * 160
                        + min(5, r["alternations"]) * 2
                        - 500 * max(0, (r["loaded_slip_m_s"] or 0.1) - 0.022)
                        + 55 * r["passed"]
                    )
        v = torch.tensor(scores, device=device).view(4, -1, 2).mean(0)
        _, idx = v.topk(6, dim=0)
        elite = samples[idx, torch.arange(2, device=device)]
        mu = 0.55 * elite.mean(0) + 0.45 * elite[0]
        sigma = (0.5 * sigma + 0.5 * elite.std(0)).maximum(floor)
        fixed[[0, 3]] = elite[0]
        up = (t[:, :, 3] > 0.095) & (t[:, :, 4] > 0.90) & (t[:, :, 11] > 0.5)
        held = up[-30:].all(0).reshape(-1, 2).sum(0).tolist()
        log.append(dict(epoch=epoch, held=held, passed=passed, weights=fixed.tolist()))
        print("SETTLE", epoch, held, passed, flush=True)
        (root / "stance.json").write_text(
            json.dumps(dict(weights=fixed.tolist(), history=log), indent=2)
        )


def cadence(rollout, side, root, args):
    """Compare stride rates with fixed roll dynamics, using repeated perturbations."""
    from report import score

    device = side.device
    fixed = torch.tensor(
        json.loads((root / "start.json").read_text())["weights"], device=device
    )
    candidates = fixed[3].repeat(32, 1)
    nominal = torch.tensor(
        json.loads((root / "contact.json").read_text())["weights"][10:12], device=device
    )
    for i in range(32):
        candidates[i, 15] -= 0.05 * (i % 8)
        factor = [1.0, 0.85, 0.7, 0.55][i // 8]
        candidates[i, 11:13] = (fixed[3, 11:13] + nominal) * factor - nominal
    log = []
    for epoch in range(3):
        assignments = torch.arange(len(side), device=device) % len(candidates)
        t = rollout("chain", candidates[assignments], 350, side * 0 + 2, 0.24)
        stats = np.zeros((len(candidates), 4))
        for i, u in enumerate(t.transpose(1, 0, 2)):
            r = score(u, 2, -15)
            stats[i % len(candidates)] += [
                1,
                r["passed"],
                r["stable"],
                min(5, r.get("alternations", 0))
                - 250 * max(0, (r.get("loaded_slip_m_s") or 0.03) - 0.03),
            ]
        merit = (100 * stats[:, 1] + 4 * stats[:, 2] + stats[:, 3]) / stats[:, 0]
        ids = np.argsort(merit)[::-1].copy()[: [8, 3, 1][epoch]]
        candidates = candidates[ids]
        fixed[3] = candidates[0]
        log.append(
            dict(stats=stats.tolist(), selected=ids.tolist(), weights=fixed.tolist())
        )
        print("RATE", epoch, stats[ids[0]], flush=True)
        (root / "stance.json").write_text(
            json.dumps(dict(weights=fixed.tolist(), history=log), indent=2)
        )
