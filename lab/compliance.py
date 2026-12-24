"""Bound the rate of joint target changes during loaded contact."""

import torch


def damp(cmd, previous, count, ready, load, slip, w):
    # Decay the capture filter over 300 ms. Each leg then responds independently.
    onset = (1 - count.float() / 15).clamp(0, 1)
    pressure = (load / 0.8).clamp(0, 1)
    hazard = ((slip - 0.015) / 0.06).clamp(0, 1) * pressure
    weight = (
        onset[:, None] * w[:, 0:1] + pressure * w[:, 1:2] + hazard * w[:, 2:3]
    ).clamp(0, 0.82)
    weight = weight * ready[:, None]
    result = cmd.clone()
    for leg, k in enumerate((0, 9)):
        result[:, k : k + 5] = torch.lerp(
            cmd[:, k : k + 5], previous[:, k : k + 5], weight[:, leg : leg + 1]
        )
    return result


def anticipate(cmd, q, normal, gyro, gap, count, ready, w):
    """Blend toward the current joint pose as the soles approach the ramp."""
    upright = ((normal[:, 2] - 0.68) / 0.22).clamp(0, 1)
    near = ((0.045 - gap.amin(1)) / 0.04).clamp(0, 1)
    approach = upright * near * (~ready)
    landing = (1 - count.float() / 12).clamp(0, 1) * ready
    gate = approach + landing
    # Limit the change to leg joints. Never write root states or contact forces.
    weight = approach * w[:, 0] + landing * w[:, 1]
    bank = gate * (w[:, 2] * gyro[:, 0].clamp(-5, 5) + w[:, 3] * normal[:, 1])
    pitch = gate * w[:, 4] * gyro[:, 1].clamp(-5, 5)
    flex = approach * w[:, 5] + landing * w[:, 6]
    result = cmd.clone()
    for sign, k in ((1, 0), (-1, 9)):
        result[:, k : k + 5] = torch.lerp(
            cmd[:, k : k + 5], q[:, k : k + 5], weight[:, None]
        )
        result[:, k + 1] += bank
        result[:, k + 2] += sign * (0.5 * flex + pitch)
        result[:, k + 3] += sign * flex
        result[:, k + 4] += sign * (0.5 * flex - pitch + gate * w[:, 7])
    return result
