"""Plotting, video frames and data loading shared by the notebooks."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from matplotlib_inline.backend_inline import set_matplotlib_formats

from offroad_ray.config import DEFAULT_ROOT

set_matplotlib_formats("jpeg", pil_kwargs={"quality": 92})   # sharp figures without very large notebooks

ROOT = Path(DEFAULT_ROOT)
MEDIA = ROOT / "media"
RESULTS = Path(__file__).resolve().parent / "results"   # stored results of the original study
LABELS = {"golden_hour_glare": "golden hour", "night_rain": "night rain", "blue_hour_dusk": "blue hour",
          "blizzard_whiteout": "blizzard", "dust_brownout": "dust brownout", "wildfire_smoke": "wildfire smoke",
          "drought_summer": "drought summer", "autumn": "autumn", "night": "night", "rain": "rain", "src": "real camera"}


def check_setup(use_gpus: bool) -> None:
    """Fail early with a clear message if the sample videos (or, with GPUs, the weights) are missing."""
    if not (MEDIA / "index.json").exists():
        raise SystemExit(f"Sample videos not found in {ROOT}. Run: python scripts/setup_data.py")
    n = sum(1 for _ in MEDIA.rglob("*.mp4"))
    print(f"COSMOS_SHARED = {ROOT}  ({n} sample videos)")
    if use_gpus and not (ROOT / "hf_home").exists():
        raise SystemExit("USE_GPUS = True needs the model weights: python scripts/setup_data.py --with-weights")
    print("Mode:", "live generation on GPUs" if use_gpus else "stored results on CPU (set USE_GPUS = True to generate)")


def scenes() -> dict:
    return json.loads((MEDIA / "index.json").read_text())["scenes"]


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def frames_at(path: str | Path, times=(0.4, 2.9, 5.4), width: int = 512) -> list[np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if ok:
            h = int(f.shape[0] * width / f.shape[1])
            out.append(cv2.cvtColor(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def show_conditions(scene_id: str, conditions: list[str], t: float = 2.9, cols: int = 3, width: int = 1024):
    """One frame (same timestamp) from the real clip and each generated condition."""
    import matplotlib.pyplot as plt
    items = ["src", *conditions]
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.6, rows * 2.6), dpi=200)
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, c in zip(np.ravel(axes), items):
        ax.imshow(frames_at(MEDIA / scene_id / f"{c}.mp4", (t,), width)[0])
        ax.set_title(LABELS.get(c, c), fontsize=11)
    fig.suptitle(scenes()[scene_id]["label"], fontsize=13, y=1.0)
    fig.tight_layout()
    plt.show()


def show_strip(paths: list[str | Path], labels: list[str], times=(0.4, 2.9, 5.4), width: int = 1024):
    """Each row is a video, each column a timestamp: shows that motion is kept over the clip."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(paths), len(times), figsize=(len(times) * 3.6, len(paths) * 2.0),
                             dpi=200, squeeze=False)
    for r, (p, lab) in enumerate(zip(paths, labels)):
        for c, f in enumerate(frames_at(p, times, width)):
            axes[r][c].imshow(f)
            axes[r][c].axis("off")
            if r == 0:
                axes[r][c].set_title(f"t = {times[c]:.1f} s", fontsize=10)
        axes[r][0].text(-0.04, 0.5, lab, transform=axes[r][0].transAxes, ha="right", va="center", fontsize=10)
    fig.tight_layout()
    plt.show()


def video(path: str | Path, width: int = 640):
    """Embed a short MP4 in the notebook output."""
    from IPython.display import Video
    return Video(str(path), embed=True, width=width, html_attributes="autoplay muted loop playsinline")
