"""Build an offline, allowlisted model release without simulator dependencies."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
folder = root / "huggingface"
files = [
    folder / name
    for name in ("README.md", "model.safetensors", "inference.py", "example.json")
]
files.append(root / "LICENSE")
metrics = root / "evidence/snapshot/reliability.json"
if not metrics.exists():
    metrics = root / "evidence/metrics.json"
files.append(metrics)
dest = root / "build" / "huggingface.zip"
dest.parent.mkdir(exist_ok=True)
manifest = []
with ZipFile(dest, "w", compression=ZIP_DEFLATED) as bundle:
    for source in files:
        data = source.read_bytes()
        manifest.append(f"{hashlib.sha256(data).hexdigest()}  {source.name}\n")
        bundle.writestr(source.name, data)
    bundle.writestr("SHA256SUMS", "".join(manifest))
print(dest)
