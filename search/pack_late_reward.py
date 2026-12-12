"""Build the private inputs for the 05_late_reward Colab notebook."""
from pathlib import Path
import tarfile

if __name__ == "__main__":
    root=Path(__file__).resolve().parents[1]
    out=root/"build/late_reward_inputs.tar.gz"
    with tarfile.open(out,"w:gz") as tar:
        for src,dst in [("build/host_game_v0.114.0.tar.gz","host_game_v0.114.0.tar.gz"),
                        ("port/apply_overlay.py","port/apply_overlay.py"),("port/fixups.patch","port/fixups.patch"),
                        ("search/late_reward_pilot32.json","late_reward_pilot32.json")]:
            tar.add(root/src,arcname=dst)
    print(out)
