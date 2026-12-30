"""CPU checks: the sample videos are complete, the configs load and replay mode works without GPUs.

  python tests/test_template.py          (or: pytest tests/test_template.py)
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from offroad_ray.config import DEFAULT_ROOT, load_config  # noqa: E402

ROOT = Path(DEFAULT_ROOT)


def test_sample_videos():
    idx = json.loads((ROOT / "media" / "index.json").read_text())
    assert len(idx["scenes"]) == 9
    for sid, s in idx["scenes"].items():
        assert (ROOT / "media" / sid / "src.mp4").exists()
        assert len(s["conditions"]) == 10
        for c in s["conditions"]:
            assert (ROOT / "media" / sid / f"{c}.mp4").exists(), (sid, c)


def test_configs():
    for name in ("quickstart", "main"):
        cfg = load_config(HERE / "configs" / f"{name}.yaml")
        assert cfg.generation.guardrails is True
    assert [c.name for c in load_config(HERE / "configs" / "quickstart.yaml").generation.conditions] == \
        ["golden_hour_glare", "night_rain"]


def test_replay_presets_match_samples():
    from offroad_ray.serve.app import sample_scenes, load_presets
    presets = {p["name"] for p in load_presets(HERE / "configs")}
    idx = json.loads((ROOT / "media" / "index.json").read_text())
    stored = {c for s in idx["scenes"].values() for c in s["conditions"]}
    assert stored <= presets
    assert len(sample_scenes(ROOT)) == 9


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"{len(fns)} checks passed against {ROOT}")
