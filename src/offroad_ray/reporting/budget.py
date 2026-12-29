"""GPU time and generation attempts used so far, from records on shared storage."""
from __future__ import annotations

from pathlib import Path

from offroad_ray.storage import read_json
from offroad_ray.config import DEFAULT_ROOT

RESULTS = Path(__file__).resolve().parents[3] / "results"


def ledger_dir(root: str | Path) -> Path:
    d = Path(root) / "runs" / "_attempt_ledger"
    d.mkdir(parents=True, exist_ok=True)
    return d


def attempts_used(root) -> int:
    return sum(1 for _ in ledger_dir(root).glob("*.json"))


def budget_status(root: str = DEFAULT_ROOT) -> dict:
    """Usage against the brief's ceilings, derived from on-disk records only."""
    pools = []
    for p in sorted(Path(root, "runs").glob("*/*/pool_summary.json")):
        s = read_json(p)
        pools.append({"ns": str(p.parent.relative_to(Path(root, "runs"))), "num_actors": s["num_actors"],
                      "wall_s": s["wall_s"], "t0": s.get("t0"), "t1": s.get("t1"), "guardrails": s.get("settings", {}).get("guardrails"),
                      "status_counts": s["status_counts"]})
    dl = 0
    for f in (RESULTS / "dataset").glob("fetch_*.json"):
        dl = max(dl, read_json(f).get("new_bytes", 0))
    raw = Path(root, "data", "tartandrive2", "raw")
    tar_bytes = sum(m.stat().st_size for m in raw.glob("*/*.tar")) if raw.exists() else 0
    # elapsed time while any GPU phase ran: union of [t0, t1] intervals (concurrent phases count once)
    iv = sorted((p["t0"], p["t1"]) for p in pools if p.get("t0") and p.get("t1"))
    union, cur = 0.0, None
    for a, b in iv:
        if cur and a <= cur[1]:
            cur[1] = max(cur[1], b)
        else:
            if cur:
                union += cur[1] - cur[0]
            cur = [a, b]
    if cur:
        union += cur[1] - cur[0]
    gpu_wall = sum(p["wall_s"] for p in pools)
    return {
        "generation_attempts": {"used": attempts_used(root), "limit": 1000000, "note": "raised 500 -> 600 (phase 3); later lifted; still counted"},
        "gpu_phase_wall_time_h": {"used": round(union / 3600, 3), "limit": 1000.0, "sum_of_pool_walls_h": round(gpu_wall / 3600, 3),
                                  "note": "elapsed union of GPU pool intervals; limit raised 2 h -> 2.5 h -> 3.0 h -> 3.5 h -> 4.0 h, then lifted (still counted); "
                                          "env-check and failed smoke inits (about 0.12 h) not included"},
        "source_download_gb": {"used": round(tar_bytes / 1e9, 2), "limit": 100},
        "pools": pools,
    }
