"""Show the latest completed evaluation separately from unfinished training."""

import json
from pathlib import Path


def describe(root):
    current = json.loads((root / "current.json").read_text())
    lines = [
        f"Rondas completas  {current['iteration']}    Validaciones estrictas consecutivas  {current['streak']}/2"
    ]
    if current["iteration"]:
        lines.append(
            "Grupo    Aciertos previos → candidato    Estrictos del candidato    Selección"
        )
        for i, k in enumerate(("1/+15", "1/-15", "2/+15", "2/-15")):
            before = current["reference"]["groups"][k]
            after = current["candidate"]["groups"][k]
            name = "nuevo" if current["accepted"][i] else "anterior"
            lines.append(
                f"{k:8s} {before['passed']:4} → {after['passed']:4}/{after['total']}                {after['strict']:4}                   {name}"
            )
    logs = sorted(root.glob("tmp*/*log"), key=lambda path: path.stat().st_mtime)
    if logs:
        log = logs[-1]
        rows = [
            s
            for s in log.read_text(errors="replace").splitlines()
            if s.startswith(("POP ", "PLAYOFF ", "METRICS ", "COMPLETE"))
        ]
        lines.append(
            f"Último registro  {log.name}    {rows[-1] if rows else 'Iniciando Isaac Lab'}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe(Path("build/continuous")))
