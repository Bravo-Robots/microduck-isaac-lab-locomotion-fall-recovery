"""Private PhysX process. Kit's renderer never touches this simulation stage."""

# ruff: noqa: E402
import os
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

app = SimulationApp(
    dict(headless=True, limit_cpu_threads=2, disable_viewport_updates=True),
    experience=os.environ["EXP_PATH"] + "/isaacsim.exp.base.zero_delay.kit",
)
from physical import serve
from pxr import Usd, UsdGeom, UsdUtils

stage = Usd.Stage.CreateInMemory()
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
cache = UsdUtils.StageCache.Get()
cache.Insert(stage)
base = Path("build/rtx")
try:
    serve(
        stage,
        app,
        base,
        None,
        np.load(base / "rig.npz"),
        lambda *a, **kw: None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
finally:
    cache.Erase(stage)
    app.close()
