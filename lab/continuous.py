"""Run independent training rounds, validating each branch before promotion."""

import json
import subprocess
import tempfile
from pathlib import Path

from .reliability import assess
from .stance_report import analyze

ROOT = Path("build/continuous")
KEYS = ["1/+15", "1/-15", "2/+15", "2/-15"]


def merit(group):
    # A clean run outweighs the same run with repeated sliding.
    return 2 * group["passed"] + group["without_five_sample_drag"] + 4 * group["strict"]


def choose(old, new):
    return [
        merit(new[k]) > merit(old[k])
        and new[k]["passed"] >= old[k]["passed"]
        and new[k]["strict"] >= old[k]["strict"]
        for k in KEYS
    ]


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    state = ROOT / "current.json"
    if not state.exists():
        # Resume the bundled selection without carrying over validation streaks.
        base = json.loads(Path("models/population/round-6.json").read_text())
        base["streak"] = 0
        save(state, base)
    while True:
        current = json.loads(state.read_text())
        if current["streak"] >= 2:
            return
        i = current["iteration"] + 1
        seed = 5000 + 3 * i
        print("ROUND", i, seed, flush=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            out = Path(folder)
            subprocess.run(
                ["./population.sh", folder, str(seed), str(state), "clean"], check=True
            )
            test = assess(analyze(out))
            ref = assess(analyze(out / "baseline"))
            accept = choose(ref["groups"], test["groups"])
            proposal = json.loads((out / "stance.json").read_text())["weights"]
            # Only two independent successful evaluations of the identical
            # incumbent can stop training. A challenger needs revalidation.
            if ref["reliable"]:
                accept = [False] * 4
            weights = [
                proposal[j] if ok else current["weights"][j]
                for j, ok in enumerate(accept)
            ]
            result = dict(
                iteration=i,
                seed=seed,
                weights=weights,
                accepted=accept,
                reference=ref,
                candidate=test,
                streak=current["streak"] + 1 if ref["reliable"] else 0,
            )
            if ref["reliable"]:
                import shutil

                shutil.copyfile(out / "baseline/eval.npz", ROOT / f"verified-{i}.npz")
            save(ROOT / f"round-{i}.json", result)
            save(state, result)
            print("ACCEPT", i, accept, flush=True)


if __name__ == "__main__":
    run()
