"""One-time setup: download the sample videos, and optionally model weights and raw footage.

  python scripts/setup_data.py                     # sample videos, about 350 MB (enough for every notebook on CPU)
  python scripts/setup_data.py --with-weights      # + the Cosmos environment and model weights, about 50 GB (needs HF_TOKEN)
  python scripts/setup_data.py --with-raw          # + TartanDrive 2.0 camera archive for the quickstart drive, about 1.5 GB

Everything goes under $COSMOS_SHARED (default /mnt/shared_storage/cosmos-video-augmentation,
or /mnt/cluster_storage/... if there is no shared storage), which every node can read. The script skips anything already present.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from offroad_ray.config import DEFAULT_ROOT, load_config  # noqa: E402

# The published results of the study: 9 drives in 10 conditions, each with its source clip.
SAMPLES_URL = "https://paint-the-trail.pages.dev/replay"
NAMES = {
    "dd5a2ee56e": "Grassy two-track", "790e27532e": "Dirt road, blue sky", "833f53f9d2": "Narrow gravel path",
    "5d20270fcc": "Straight dirt lane", "242efb7e7e": "Rocky meadow trail", "6e36465c49": "Wet gravel road",
    "fb9d3bafac": "Rocks under trees", "1b210bceff": "Power-line road", "9ab6805b7c": "Open gravel flat",
}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "cosmos-video-augmentation-setup"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def get_samples(root: Path) -> None:
    media = root / "media"
    if (media / "index.json").exists():
        print(f"sample videos: already in {media}")
        return
    scenes = json.loads(fetch(f"{SAMPLES_URL}/index.json"))["scenes"]
    files = [f"{sid}/{name}" for sid, s in scenes.items()
             for name in ("src.mp4", "thumb.jpg", *(f"{c}.mp4" for c in s["conds"]))]

    def download(name: str) -> None:
        out = media / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(fetch(f"{SAMPLES_URL}/v/{name}"))

    print(f"sample videos: downloading {len(files)} files, about 350 MB")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(download, files))
    index = {sid: {"label": NAMES.get(sid, s["run_id"]), "run_id": s["run_id"], "conditions": list(s["conds"])}
             for sid, s in scenes.items()}
    (media / "index.json").write_text(json.dumps({"scenes": index}, indent=1))   # written last: marks the download complete
    print(f"sample videos: ready in {media}")


def get_weights(root: Path) -> None:
    """Build the Cosmos environment, then use it to stage the pinned checkpoints into $COSMOS_SHARED/hf_home."""
    from offroad_ray.inference.requests import engine_settings
    if not os.environ.get("HF_TOKEN"):
        sys.exit("Set HF_TOKEN and accept the NVIDIA Open Model License for nvidia/Cosmos-Transfer2.5-2B, "
                 "nvidia/Cosmos-Predict2.5-2B, nvidia/Cosmos-Guardrail1 and nvidia/Cosmos-Reason1-7B on Hugging Face.")
    cfg = load_config(HERE / "configs" / "quickstart.yaml")
    env_root = os.environ.get("COSMOS_ENV_ROOT", str(root))
    subprocess.run(["bash", str(HERE / "scripts" / "build_cosmos_env.sh")], env={**os.environ, "OFFROAD_ROOT": env_root}, check=True)
    s = engine_settings(cfg, str(root / "runs" / "_setup"), hf_offline=False)
    env = {**os.environ, "HF_HOME": str(cfg.paths.hf_home), "HF_HUB_ENABLE_HF_TRANSFER": "1"}
    out = root / "weights_manifest.json"
    print(f"weights: staging into {cfg.paths.hf_home} (about 40 GB, 10 to 20 minutes)")
    subprocess.run([s["cosmos_python"], str(HERE / "offroad_ray" / "stage_checkpoints.py"), str(out)], env=env, check=True)
    print(f"weights: done, manifest {out}")


def get_raw(config: str) -> None:
    subprocess.run([sys.executable, "-m", "offroad_ray.cli", "fetch", str(HERE / config)], cwd=HERE, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-weights", action="store_true")
    ap.add_argument("--with-raw", action="store_true")
    ap.add_argument("--raw-config", default="configs/quickstart.yaml")
    a = ap.parse_args()
    root = Path(DEFAULT_ROOT)
    get_samples(root)
    if a.with_weights:
        get_weights(root)
    if a.with_raw:
        get_raw(a.raw_config)


if __name__ == "__main__":
    main()
