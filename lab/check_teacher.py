"""Numerically verify the batched stand-up network against the ONNX graph."""

import numpy as np
import onnx
import torch
from learn import frozen_teacher
from onnx.reference import ReferenceEvaluator

rng = np.random.default_rng(42)
samples = rng.normal(size=(32, 61)).astype(np.float32)
session = ReferenceEvaluator(onnx.load("third_party/policies/alpha_stand.onnx"))
expected = np.concatenate([session.run(None, {"obs": x[None]})[0] for x in samples])
actual = frozen_teacher("cpu")(torch.from_numpy(samples)).numpy()
np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-5)
print("Maximum absolute deviation", float(abs(actual - expected).max()))
