"""Standalone CPU inference for the ten bounded landing corrections."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn


@torch.inference_mode()
def predict(state):
    data = load_file(Path(__file__).with_name("model.safetensors"))
    x = torch.as_tensor(state, dtype=torch.float32, device="cpu")
    if x.ndim not in (1, 2) or x.shape[-1] != 47 or not torch.isfinite(x).all():
        raise ValueError("Expected 47 finite values per landing")
    actor = nn.Sequential(
        nn.Linear(47, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 10)
    )
    mean, std, scale = (data.pop(k) for k in ("mean", "std", "scale"))
    actor.load_state_dict(data)
    return actor(((x - mean) / std).clamp(-4, 4)).tanh() * scale


if __name__ == "__main__":
    import json

    print(predict(json.loads(Path(__file__).with_name("example.json").read_text())))
