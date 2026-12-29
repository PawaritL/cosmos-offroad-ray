"""What to generate: one request per clip x condition x seed x control weight."""
from __future__ import annotations

import os
from pathlib import Path

from offroad_ray.ids import request_id
from offroad_ray.storage import read_json

CODE_VERSION = "gen-v1"


def build_requests(cfg, clip: dict, ns_dir: str) -> list[dict]:
    """All variants of one prepared clip."""
    g = cfg.generation
    reqs = []
    for cond in g.conditions:
        for seed in g.seeds:
            for cw in g.control_weights:
                rid = request_id(
                    clip_checksum=clip["clip_sha256"], prep_hash=clip["prep_hash"], model=g.model,
                    cosmos_commit=g.cosmos_commit, checkpoint_revision=g.checkpoint_revision,
                    prompt=cond.prompt, seed=seed, control_weight=cw, num_steps=g.num_steps,
                    resolution=g.resolution, guardrails=g.guardrails, code_version=CODE_VERSION)
                reqs.append({
                    "request_id": rid, "ns_dir": ns_dir, "clip_id": clip["clip_id"],
                    "condition": cond.name, "seed": seed, "control_weight": cw,
                    "sample": {
                        "prompt": cond.prompt, "video_path": clip["clip_path"], "seed": seed,
                        "num_steps": g.num_steps, "resolution": g.resolution,
                        "max_frames": cfg.clips.num_frames, "num_video_frames_per_chunk": cfg.clips.num_frames,
                        "keep_input_resolution": g.keep_input_resolution,
                        "edge": {"control_path": clip["control_path"], "control_weight": cw,
                                 "preset_edge_threshold": cfg.control.preset_edge_threshold},
                    },
                    "expect": {"frames": int(clip["model_input_frames"]), "width": int(clip["model_input_width"]),
                               "height": int(clip["model_input_height"]), "fps": float(clip["model_input_fps"])},
                })
    return reqs


def engine_settings(cfg, ns_dir: str, *, hf_offline: bool) -> dict:
    """Where Cosmos is installed and how to start it."""
    # The template image builds Cosmos under /opt/cosmos; otherwise it lives on shared storage.
    cosmos_root = Path(os.environ.get("COSMOS_ENV_ROOT", "/opt/cosmos" if Path("/opt/cosmos/envs").exists() else cfg.paths.root))
    env_dir = cosmos_root / "envs" / os.environ.get(
        "OFFROAD_COSMOS_ENV_ID", "ct25-v1.5.4-45c6f0fb-cu130-py3.13")
    ready = env_dir / "READY.json"
    if not ready.exists():
        raise RuntimeError(f"Cosmos environment not READY: {ready}")
    meta = read_json(ready)
    if meta["cosmos_commit"] != cfg.generation.cosmos_commit:
        raise RuntimeError(f"env commit {meta['cosmos_commit']} != config {cfg.generation.cosmos_commit}")
    return {
        "cosmos_python": str(env_dir / "venv" / "bin" / "python"),
        "cosmos_src": str(cosmos_root / "src" / f"cosmos-transfer2.5-{meta['cosmos_commit'][:12]}"),
        "hf_home": str(cfg.paths.hf_home), "hf_offline": hf_offline,
        "scratch": cfg.paths.scratch, "log_dir": str(Path(ns_dir) / "logs"),
        "model": cfg.generation.model, "guardrails": cfg.generation.guardrails,
        "init_timeout_s": cfg.serve.init_timeout_s, "request_timeout_s": cfg.serve.request_timeout_s,
        "env_id": meta["env_id"],
    }
