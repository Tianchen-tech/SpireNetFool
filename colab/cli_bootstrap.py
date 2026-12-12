"""Headless Google Colab CLI bootstrap for SpireNetFool (zero Drive mount, zero browser).

Prerequisites on the remote VM (/content/):
  - /content/host_game_v0.114.0.tar.gz
  - /content/port/apply_overlay.py
  - /content/port/fixups.patch

Run via:
  colab exec -s <session> --timeout 600 -f colab/cli_bootstrap.py
"""
from __future__ import annotations

import glob
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib

# 1. Fix .NET 9 cgroup namespace crash on Colab
if Path("/proc/self/cgroup").read_text().strip() != "0::/":
    os.unshare(os.CLONE_NEWCGROUP)
print("cgroup:", Path("/proc/self/cgroup").read_text().strip(), flush=True)

os.environ.update({
    "REPO": "/content/spirenet",
    "RUNS": "/content/runs",
    "DOTNET_ROOT": "/root/.dotnet",
    "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    "DOTNET_NOLOGO": "1",
})
if "/root/.dotnet" not in os.environ["PATH"].split(":"):
    os.environ["PATH"] = "/root/.dotnet:" + os.environ["PATH"]


def run_sh(cmd: str, cwd: str | None = None) -> None:
    p = subprocess.run(["bash", "-euo", "pipefail", "-c", cmd], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.stdout:
        print(p.stdout, end="", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {cmd[:120]}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# 2. Show hardware
run_sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && nproc && free -h | head -2")

# 3. Install .NET 9 SDK
run_sh(r'''
if ! dotnet --list-sdks 2>/dev/null | grep -q '^9\.'; then
  curl -sSL --fail https://dot.net/v1/dotnet-install.sh -o /content/dotnet-install.sh
  bash /content/dotnet-install.sh --channel 9.0 --install-dir "$DOTNET_ROOT" > /content/dotnet-install.log 2>&1 \
    || { tail -20 /content/dotnet-install.log; exit 1; }
fi
dotnet --list-sdks
''')

# 4. Clone SpireNet v2.2 & unpack host_game
run_sh(r'''
if [ ! -d "$REPO/.git" ]; then
  git clone -q --depth 1 --branch v2.2 https://github.com/YuuLuo/spirenet.git "$REPO"
fi
cd "$REPO"
head=$(git rev-parse HEAD)
[ "$head" = 192d5c650e8156481db515c67fc5fa182e6c7a13 ] || { echo "SpireNet commit mismatch: $head"; exit 1; }
if [ ! -f host/game/sts2.dll ]; then
  mkdir -p host/game
  tar -xzf /content/host_game_v0.114.0.tar.gz -C host/game
fi
echo "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d  host/game/sts2.dll" | sha256sum -c -
echo "930ad636b677c4088f68aa3490191884b474cc43877fa27d872951e9524fd6eb  host/game/fair-localization-eng.json" | sha256sum -c -
echo "SpireNet v2.2 + host_game OK"
''')

# 5. Apply SpireAdvisor overlay + fixups.patch
run_sh(r'''
SA=/content/spire-advisor
SA_COMMIT=5ee19efb6a881a64a13aa5c5f99d633559843925
if [ ! -d "$SA/.git" ]; then
  git init -q "$SA"
  git -C "$SA" fetch -q --depth 1 https://github.com/YuuLuo/spire-advisor.git "$SA_COMMIT"
  git -C "$SA" checkout -q FETCH_HEAD
fi
[ "$(git -C "$SA" rev-parse HEAD)" = "$SA_COMMIT" ] || { echo "SpireAdvisor commit mismatch"; exit 1; }
if [ ! -f "$REPO/OVERLAY.json" ]; then
  python3 -I /content/port/apply_overlay.py "$REPO" "$SA" --fixups /content/port/fixups.patch
fi
echo "Overlay OK"
''')

# 6. Build SpireHost dist
run_sh(r'''
cd "$REPO"
if ls host/dist/*-colab/dist.json > /dev/null 2>&1; then
  echo "SpireHost dist cached: $(ls -d host/dist/*-colab | tail -1)"
else
  bash host/make-publicized.sh > /content/build-publicize.log 2>&1 || { tail -30 /content/build-publicize.log; exit 1; }
  dotnet build host/SpireHost/SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false \
    > /content/build-host.log 2>&1 || { tail -40 /content/build-host.log; exit 1; }
  host/out/bin/SpireHost/release/SpireHost --export-vocab host/out/vocab-export --merge host/vocab/vocab.json \
    > /content/export-vocab.json 2> /content/export-vocab.err || { tail -30 /content/export-vocab.err; exit 1; }
  cp host/out/vocab-export/catalog.json host/vocab/
  bash host/make-dist.sh colab > /content/make-dist.log 2>&1 || { tail -40 /content/make-dist.log; exit 1; }
  echo "SpireHost dist built OK"
fi
''')

# 7. Download FOOL v2.2 EMA checkpoint
run_sh(r'''
mkdir -p "$REPO/checkpoints"
cd "$REPO/checkpoints"
F=FOOL-s44fr4-h15-v255133-ema.pt
[ -f "$F" ] || curl -sSL --fail -o "$F" "https://github.com/YuuLuo/spirenet/releases/download/v2.2/$F"
echo "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0  $F" | sha256sum -c -
''')

# 8. Write colab.toml and colab_search.toml
repo = Path(os.environ["REPO"])
dists = sorted(glob.glob(f"{repo}/host/dist/*-colab"))
assert dists, "No compiled dist found"
dist = dists[-1]
hosts_dir = repo / "py/configs/hosts"
colab_toml = f'''# SpireHost dist built via colab-cli
command = ["dotnet", "{dist}/SpireHost.dll", "--serve"]
vocab = "{dist}/vocab/vocab.json"
catalog = "{dist}/vocab/catalog.json"

[env]
SPIREHOST_GAME_DIR = "{repo}/host/game"
LC_ALL = "C.UTF-8"
'''
(hosts_dir / "colab.toml").write_text(colab_toml, encoding="utf-8")

search_toml = colab_toml.replace('"--serve"]', '"--serve", "--search"]')
for key, value in tomllib.loads((hosts_dir / "linux_search.toml").read_text(encoding="utf-8"))["env"].items():
    if key.startswith("DOTNET_"):
        search_toml += f'{key} = "{value}"\n'
(hosts_dir / "colab_search.toml").write_text(search_toml, encoding="utf-8")
print("BOOTSTRAP COMPLETE! dist =", dist, flush=True)
