"""Package the project's private simulator inputs and the current pilot policy for Colab."""
from pathlib import Path
import tarfile
import tempfile


def main():
    project = Path(__file__).resolve().parents[1]
    out = project / "build/fool_search_inputs.tar.gz"
    names = ["build/host_game_v0.114.0.tar.gz", "port/apply_overlay.py", "port/fixups.patch",
             "search/final_boss.patch", "search/final_boss_search.py", "search/pilot8.json",
             "search/run_paired.py", "search/challenge12.json"]
    for name in names:
        if not (project / name).is_file():
            raise FileNotFoundError(project / name)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        temp = Path(scratch) / out.name
        with tarfile.open(temp, "w:gz") as bundle:
            for name in names:
                bundle.add(project / name, arcname=name.removeprefix("build/"))
        temp.replace(out)
    print(out)


if __name__ == "__main__":
    main()
