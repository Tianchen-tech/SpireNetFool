"""Pack a distillation run for `colab download`: DISTILL_PACK=records (default) has the game records and logs only, so
it can be pulled while the run goes on; DISTILL_PACK=all adds the ExIt shards and any fine-tune output in the folder."""
import os
from pathlib import Path
import tarfile

out = Path(os.environ["AB_OUT"])
full = os.environ.get("DISTILL_PACK", "records") == "all"
archive = Path("/content/distill_all.tar.gz" if full else "/content/ab_partial.tar.gz")
tmp = archive.with_suffix(".tmp")
files = sorted([*out.glob("pair-*.json"), *out.glob("failures.jsonl"), *out.glob("*.json"), *out.glob("logs/*.out")])
if full:
    files += sorted([*out.glob("shards/*/*.pt"), *out.glob("finetune*/*.json"), *out.glob("finetune*/*.out")])
with tarfile.open(tmp, "w:gz") as tf:
    for f in sorted(set(files)):
        tf.add(f, arcname=f"{out.name}/{f.relative_to(out)}")
tmp.replace(archive)
print("PARTIAL", sum(f.name.startswith("pair-") for f in files), archive.stat().st_size, flush=True)
