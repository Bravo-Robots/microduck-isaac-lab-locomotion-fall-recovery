"""Export actor-only weights and verify every recorded landing against PPO."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from huggingface.inference import predict
from lab.landing_ppo import Residual

out = Path("huggingface")
source = Residual(Path("models/landing"), "cpu", True)
save_file(
    dict(
        source.actor.state_dict(), mean=source.mean, std=source.std, scale=source.scale
    ),
    out / "model.safetensors",
)
x = torch.tensor(np.load("evidence/snapshot/landing.npz")["state"], dtype=torch.float32)
x = x[x[:, -1] != 0]
with torch.inference_mode():
    reference = source.act(x, torch.zeros((len(x), 16)))[
        :, [1, 2, 3, 5, 9, 10, 11, 12, 14, 15]
    ]
    torch.testing.assert_close(predict(x), reference, rtol=0, atol=0)
(out / "example.json").write_text(json.dumps(x[0].tolist()) + "\n")
print("Verified landing states", len(x))
