"""Replicated selection on complete PhysX episodes with signed slope specialists."""

import json

import numpy as np
import torch
from report import score
from sampling import assignments, diverse_order, profiles, slip_cost, support_score


def optimize(rollout, side, root, args):
    group, candidate = assignments(len(side), args.target_negative)
    side = torch.as_tensor(1 + group // 2, device=side.device)
    rng = np.random.default_rng(args.seed)
    base = json.loads((root / "start.json").read_text())["weights"]
    scale = np.array(
        [
            0.04,
            0.012,
            0.02,
            0.008,
            0.01,
            0.007,
            0.01,
            0.013,
            0.008,
            0.015,
            0.022,
            0.006,
            0.006,
            1,
            1.5,
            0.025,
            0.03,
            0.007,
            0.02,
            0.007,
            0.01,
            3,
            0.015,
            0.007,
            0.01,
            0.01,
            0.01,
            0.01,
            0.09,
            0.04,
        ]
    )
    if args.target_negative:
        base = profiles(base, 46)
        scale = np.r_[scale, [0.22, 0.09, 0.28, 0.14, 0.12, 0.02, 0.004, 0.045]]
        scale = np.r_[scale, [0.15, 0.12, 0.005, 0.04, 0.005, 0.05, 0.04, 0.015]]
    base = np.array(base)
    pool = np.repeat(base[None], 32, axis=0)
    # Exchange rise, launch and cruise independently between mirrored conditions.
    for i in range(1, 8):
        for bit, cols in enumerate(
            ([0, 1, *range(16, 22)], range(2, 16), range(22, 30))
        ):
            if i & (1 << bit):
                pool[i][:, list(cols)] = base[::-1][:, list(cols)]
    history = []
    for epoch in range(args.updates):
        if epoch:
            pool[4:] = pool[rng.integers(0, 4, 28)]
        first = 4 if epoch else 8
        for i in range(first, 32):
            cols = [
                slice(None),
                slice(2, 16),
                slice(16, 22),
                slice(22, 30),
                slice(10, 16),
                slice(0, 2),
            ][i % 6]
            pool[i, :, cols] += (
                rng.normal(size=base.shape) * scale * rng.choice([0.12, 0.25, 0.5, 1.0])
            )[:, cols]
        if args.target_negative:
            # Start with pre-contact control, then co-optimize capture and gait.
            first_feedback = 4 if epoch < 4 else 19
            for j in range(first_feedback, 32):
                parent = j % 4 if epoch else 0
                pool[j] = pool[parent]
                start = 38 if epoch < 4 or j % 3 else 30
                pool[j, :, start:] += (
                    rng.normal(size=(4, 46 - start))
                    * scale[start:]
                    * rng.choice([0.12, 0.35, 0.7, 1.0])
                )
            pool[:, :, 30:] = np.clip(
                pool[:, :, 30:],
                [
                    0,
                    0,
                    0,
                    0,
                    0,
                    -0.04,
                    -0.015,
                    -0.15,
                    0,
                    0,
                    -0.018,
                    -0.18,
                    -0.018,
                    -0.15,
                    -0.15,
                    -0.06,
                ],
                [
                    0.78,
                    0.45,
                    0.8,
                    0.55,
                    0.55,
                    0.08,
                    0.015,
                    0.15,
                    0.65,
                    0.6,
                    0.018,
                    0.18,
                    0.018,
                    0.15,
                    0.15,
                    0.06,
                ],
            )
        weights = pool[candidate, group]
        t = rollout(
            "chain",
            torch.as_tensor(weights, dtype=torch.float32, device=side.device),
            350,
            side,
            0.24,
        )
        stats = np.zeros((32, 4, 3))
        clean_walks = np.zeros((32, 4))
        for i, u in enumerate(t.transpose(1, 0, 2)):
            k = int(group[i])
            r = score(u, 1 + k // 2, 15 * (-1) ** (k % 2))
            merit = r["max_stable_s"] * 0.1
            if r["stable"]:
                merit += (
                    min(1, r["forward_m"] / 0.06)
                    + min(1, r["alternations"] / 3)
                    - min(2, (r["loaded_slip_m_s"] or 0.1) / 0.03)
                )
            if args.clean_support and r["stable"]:
                # Learn from failed attempts too, but never reward standing still.
                progress = np.clip(r["forward_m"] / 0.06, 0, 1) * min(
                    1, r["alternations"] / 3
                )
                merit += support_score(u, r["start_s"]) * (
                    1 if r["passed"] else 0.4 * progress
                )
                if args.target_negative:
                    cost = slip_cost(u, r["start_s"])
                    if r["passed"]:
                        clean_walks[candidate[i], k] += 1 / (1 + cost)
                    merit += (4 - cost) * (1 if r["passed"] else 0.25 * progress)
            stats[candidate[i], k] += [r["passed"], r["stable"], merit]
        order = diverse_order(stats, clean_walks)
        pool = pool[order, np.arange(4)]
        best = stats[order[0], np.arange(4)]
        print("POP", epoch, best[:, :2].tolist(), flush=True)
        history.append(
            dict(
                best=best.tolist(),
                elite=pool[:4].tolist(),
                diverse=bool(args.target_negative),
            )
        )
        tmp = root / "population.tmp"
        tmp.write_text(
            json.dumps(dict(weights=pool[0].tolist(), history=history), indent=2)
        )
        tmp.replace(root / "stance.json")


def playoff(rollout, side, root, args):
    """Retest incumbents and strong challengers on fresh random falls."""
    group, candidate = assignments(len(side), args.target_negative)
    side = torch.as_tensor(1 + group // 2, device=side.device)
    rng = np.random.default_rng(args.seed)
    history = json.loads((root / "search.json").read_text())["history"]
    base = json.loads((root / "start.json").read_text())["weights"]
    width = len(history[0]["elite"][0][0])
    if width >= 38:
        base = profiles(base, width)
    base = np.array(base)
    pool = np.stack(
        [base]
        + [
            np.array(row)
            for h in history
            for row in h["elite"][: 2 if h.get("diverse") else 1]
        ]
    )
    # Deduplicate each branch independently before allocating replicas.
    branches = [np.unique(p, axis=0) for p in pool.transpose(1, 0, 2)]
    log = []
    for epoch in range(args.updates):
        ids = np.empty(len(side), dtype=int)
        w = np.empty((len(side), base.shape[1]))
        for k, branch in enumerate(branches):
            mask = group == k
            ids[mask] = rng.permutation(np.arange(mask.sum()) % len(branch))
            w[mask] = branch[ids[mask]]
        t = rollout(
            "chain",
            torch.as_tensor(w, dtype=torch.float32, device=side.device),
            350,
            side,
            0.24,
        )
        stats = [np.zeros((len(b), 4)) for b in branches]
        for i, u in enumerate(t.transpose(1, 0, 2)):
            k = int(group[i])
            r = score(u, 1 + k // 2, 15 * (-1) ** (k % 2))
            clean = 0
            if r["passed"]:
                v = u[round(r["start_s"] * 50) :, 9:11]
                clean = 1 - float((v > 0.03).mean())
                if args.clean_support:
                    clean += support_score(u, r["start_s"])
                    if args.target_negative:
                        clean += 3 - 0.7 * slip_cost(u, r["start_s"])
            stats[k][ids[i]] += [1, r["passed"], r["stable"], clean]
        for k, b in enumerate(branches):
            merit = (stats[k] @ [0, 10, 1, 2]) / stats[k][:, 0]
            branches[k] = b[np.argsort(-merit)[: max(1, len(b) // 2)]]
        weights = [b[0].tolist() for b in branches]
        log.append(dict(stats=[s.tolist() for s in stats], weights=weights))
        print("PLAYOFF", epoch, [s[:, 1].sum() for s in stats], flush=True)
        (root / "stance.json").write_text(
            json.dumps(dict(weights=weights, history=log), indent=2)
        )
