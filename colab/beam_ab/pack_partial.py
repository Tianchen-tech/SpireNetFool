"""Pack the finished pairs and logs of a supervised A/B run for `colab download` (while it is still running)."""
import os
from pathlib import Path
import tarfile

out = Path(os.environ["AB_OUT"])
archive = Path("/content/ab_partial.tar.gz")
tmp = archive.with_suffix(".tmp")
files = sorted([*out.glob("pair-*.json"), *out.glob("failures.jsonl"), *out.glob("logs/*.out")])
with tarfile.open(tmp, "w:gz") as tf:
    for f in files:
        tf.add(f, arcname=f"{out.name}/{f.relative_to(out)}")
tmp.replace(archive)
print("PARTIAL", sum(f.name.startswith("pair-") for f in files), archive.stat().st_size, flush=True)
