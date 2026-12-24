"""Headless Isaac Lab training. Run from repository root via lab.sh."""

# ruff: noqa: E402
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--envs", type=int, default=256)
parser.add_argument("--updates", type=int, default=100)
parser.add_argument("--seed", type=int, default=83)
parser.add_argument("--resume")
parser.add_argument("--curriculum", action="store_true")
parser.add_argument(
    "--stage",
    choices=[
        "stance",
        "step",
        "landing",
        "contact",
        "rise",
        "shift",
        "walk",
        "join",
        "reverse",
        "chain",
        "all",
    ],
    default="all",
)
parser.add_argument("--evaluate", action="store_true")
parser.add_argument(
    "--profile",
    choices=["original", "grid", "transfer", "plant", "handoff"],
    default="original",
)
parser.add_argument("--output", default="build/ppo")
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--short-stride", action="store_true")
parser.add_argument(
    "--landing-only",
    action="store_true",
    help="Evaluate side 2 on a negative 15 degree cross slope",
)
parser.add_argument(
    "--sustain", action="store_true", help="Learn a shorter steady stride after landing"
)
parser.add_argument(
    "--both-sides",
    action="store_true",
    help="Balance both fall directions on both cross slopes",
)
parser.add_argument(
    "--paired-grades",
    action="store_true",
    help="Additional test of side 1 at +15 and side 2 at -15",
)
parser.add_argument(
    "--focus-first",
    action="store_true",
    help="Fine-tune a specialist on side 1 at +15 degrees",
)
parser.add_argument(
    "--refine-step", action="store_true", help="Continue PPO over seven-second episodes"
)
parser.add_argument(
    "--hybrid",
    action="store_true",
    help="Apply step corrections only to measured negative roll on negative grades",
)
parser.add_argument("--robust-stance", action="store_true")
parser.add_argument("--screen-stance", action="store_true")
parser.add_argument("--endurance", action="store_true")
parser.add_argument(
    "--downhill", action="store_true", help="Train first side on negative cross slope"
)
parser.add_argument("--polish", action="store_true")
parser.add_argument("--settle", action="store_true")
parser.add_argument(
    "--second-side",
    action="store_true",
    help="Specialize the negative grade search for side 2",
)
parser.add_argument("--cadence", action="store_true")
parser.add_argument("--population", action="store_true")
parser.add_argument("--playoff", action="store_true")
parser.add_argument("--stance-ppo", action="store_true")
parser.add_argument("--clean-support", action="store_true")
parser.add_argument("--target-negative", action="store_true")
args = parser.parse_args()
if args.target_negative and (not args.clean_support or args.envs != 1536):
    parser.error(
        "--target-negative requires clean population training with 1536 environments"
    )
if args.clean_support and not (args.population or args.playoff):
    parser.error("--clean-support requires population training or selection")
if args.stance_ppo and (
    args.stage != "stance" or args.population or args.playoff or args.downhill
):
    parser.error("--stance-ppo requires the stance stage without parameter search")
if args.population or args.playoff:
    if (
        (args.population and args.playoff)
        or args.stage != "stance"
        or not args.curriculum
        or args.evaluate
        or args.envs % 128
        or args.envs < 512
        or args.updates < 1
        or args.downhill
        or args.focus_first
        or args.landing_only
    ):
        parser.error(
            "Choose one population mode with stance training and multiples of 128 environments (minimum 512)"
        )
if args.cadence and not (
    args.stage == "stance" and args.downhill and args.envs >= 32 and not args.evaluate
):
    parser.error("Use --cadence with --stage stance --downhill for calibration")
if args.second_side and not args.downhill:
    parser.error("--second-side requires --downhill")
if args.settle and (
    args.stage != "stance" or args.envs % 8 or args.envs < 48 or args.evaluate
):
    parser.error(
        "--settle requires stance training, minimum 48 environments divisible by 8"
    )
if args.polish and (args.stage != "stance" or args.envs % 16 or args.envs < 80):
    parser.error(
        "Use --polish with stance and a multiple of 16 environments, minimum 80"
    )
if args.downhill and (args.stage != "stance" or args.evaluate or args.envs < 32):
    parser.error("Use --downhill with stance training and at least 32 environments")
if (
    args.robust_stance
    or args.screen_stance
    or args.endurance
    or args.downhill
    or args.polish
    or args.settle
) and (args.stage != "stance" or args.evaluate):
    parser.error("Specialization flags require stance training")
if args.stage == "stance":
    if (
        not args.curriculum
        or args.envs < 24
        or (
            (args.robust_stance or args.endurance)
            and (args.envs % 16 or args.envs < 64)
        )
    ):
        parser.error(
            "Stance requires curriculum mode, at least 24 environments, or 64 in multiples of 16 for repeats"
        )
if args.hybrid and not (args.stage == "step" and args.evaluate):
    parser.error("--hybrid requires step evaluation")
if args.refine_step and (args.stage != "step" or args.evaluate):
    parser.error("--refine-step requires step training")
if args.stage in ("step", "landing") and (not args.curriculum or args.landing_only):
    parser.error("landing requires --curriculum and does not support --landing-only")
if args.focus_first and not (
    args.stage == "landing"
    and args.curriculum
    and not args.landing_only
    and not args.paired_grades
    and not args.both_sides
):
    parser.error("--focus-first requires an isolated landing experiment")
if args.paired_grades and not (
    args.stage in ("step", "landing")
    and args.evaluate
    and args.curriculum
    and not args.landing_only
):
    parser.error("--paired-grades requires landing evaluation")
if args.both_sides and (not args.curriculum or not args.evaluate or args.landing_only):
    parser.error("--both-sides requires curriculum evaluation without --landing-only")
if args.landing_only and not (args.curriculum and args.evaluate):
    parser.error("--landing-only requires --curriculum --evaluate")
if args.curriculum and (args.envs < 12 or args.envs % 4):
    parser.error("Curriculum requires a multiple of four environments, at least 12")
launcher = AppLauncher(args)
app = launcher.app
import isaaclab.sim as sim
import numpy as np
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path("rtx").resolve()))
from physical import build, shape


def scene():
    ctx = sim.SimulationContext(
        sim.SimulationCfg(dt=0.005, device=args.device, render_interval=100000)
    )
    stage = ctx.stage
    rig = np.load("build/rtx/rig.npz")
    src = Usd.Stage.CreateInMemory()
    build(src, rig)
    template = Usd.Stage.CreateInMemory()
    template.SetDefaultPrim(UsdGeom.Xform.Define(template, "/Robot").GetPrim())
    for name in ("/Duck", "/Joints"):
        Sdf.CopySpec(src.GetRootLayer(), name, template.GetRootLayer(), "/Robot" + name)
    for i in range(2, 16):
        j = UsdPhysics.Joint(template.GetPrimAtPath(f"/Robot/Joints/J{i}"))
        for rel in (j.GetBody0Rel(), j.GetBody1Rel()):
            rel.SetTargets(["/Robot" + str(rel.GetTargets()[0])])
    rng = np.random.default_rng(args.seed)
    grades = rng.uniform(8, 17, args.envs)
    grades[::4] = 15
    if args.evaluate or args.curriculum:
        grades.fill(15)
    grades[1::2] *= -1
    if args.target_negative:
        grades[1024:] = -15
    if args.landing_only or (
        args.curriculum and args.stage == "contact" and not args.evaluate
    ):
        grades.fill(-15)
    if args.focus_first:
        grades.fill(15)
    if args.downhill:
        grades.fill(-15)
    origins = []
    for i, g in enumerate(grades):
        path = f"/World/envs/env_{i}"
        center = (float(i % 16 * 6), float(i // 16 * 6), 0.0)
        origins.append(center)
        UsdGeom.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*center))
        stage.DefinePrim(path + "/Robot").GetReferences().AddReference(
            template.GetRootLayer().identifier
        )
        rad = np.radians(g)
        ramp = shape(
            stage,
            path + "/Ramp",
            [0, 0.05 * np.sin(rad), -0.05 * np.cos(rad)],
            [2.5, 2.5, 0.05],
        )
        ops = ramp.GetOrderedXformOps()
        rot = ramp.AddRotateXOp()
        rot.Set(float(g))
        ramp.SetXformOpOrder([ops[0], rot, ops[1]])
    feet = [
        ContactSensor(
            ContactSensorCfg(
                prim_path=f"/World/envs/env_.*/Robot/Duck/B{k}", update_period=0.0
            )
        )
        for k in (6, 15)
    ]
    ctx.reset()
    art = ctx.physics_sim_view.create_articulation_view(
        "/World/envs/env_*/Robot/Duck/B1"
    )
    print(
        "READY",
        art.count,
        art.shared_metatype.dof_names,
        art.shared_metatype.link_names,
        art.get_root_transforms()[:2],
        flush=True,
    )
    for sensor in feet:
        print(
            "SENSOR",
            sensor.data.net_forces_w.shape,
            sensor.body_physx_view.prim_paths[:3],
            flush=True,
        )
    assert art.count == args.envs
    if args.evaluate:
        args.updates = 0
    if args.updates or args.resume or args.evaluate:
        from learn import run

        run(ctx, art, feet, rig, np.array(origins), grades, args)
        if args.evaluate:
            from report import summarize

            print("METRICS", summarize(Path(args.output) / "eval.npz"), flush=True)
    print("COMPLETE", flush=True)


try:
    scene()
except Exception:
    import traceback

    traceback.print_exc()
    raise
finally:
    app.close(wait_for_replicator=False, skip_cleanup=True)
