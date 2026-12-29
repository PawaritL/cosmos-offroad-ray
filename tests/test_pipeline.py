"""The streaming pipeline on real Ray Data, with Serve, Cosmos and video work faked.

Starts a private local Ray, so it only runs on request:
    OFFROAD_LOCAL_CLUSTER=1 pytest tests/test_pipeline.py
"""
import asyncio
import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

if os.environ.get("OFFROAD_LOCAL_CLUSTER") != "1":
    pytest.skip("set OFFROAD_LOCAL_CLUSTER=1 to start a private local Ray", allow_module_level=True)

import ray  # noqa: E402
from ray.exceptions import ActorDiedError  # noqa: E402

try:
    from ray import serve  # noqa: E402, F401
except ImportError:
    sys.modules["ray.serve"] = MagicMock()   # Serve is faked below anyway

from offroad_ray import pipeline  # noqa: E402
from offroad_ray.config import ExperimentConfig  # noqa: E402


class FakeServe:
    """Stands in for ``ray.serve`` and for the deployment handle."""

    def __init__(self, log: Path, lose: int):
        self.log, self.lose = log, lose
        self.generate = self

    def run(self, *args, **kwargs): self.note("deploy")
    def delete(self, name): self.note("delete")
    def get_app_handle(self, name): return self

    def note(self, what):
        with open(self.log, "a") as f:
            f.write(f"{time.time()} {what}\n")

    async def remote(self, req):
        self.note(f"generate {req['clip_id']}")
        await asyncio.sleep(0.1)
        if self.lose:
            self.lose -= 1
            raise ActorDiedError()
        return {"status": "generated_unreviewed", "output_path": "/out.mp4"}


@pytest.fixture(scope="module", autouse=True)
def local_ray():
    os.environ["PYTHONPATH"] = str(Path(pipeline.__file__).parents[1])
    ray.init(num_cpus=6, include_dashboard=False, log_to_driver=False)
    # ship the patched module itself, so tasks see the fakes
    ray.cloudpickle.register_pickle_by_value(pipeline)
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    yield
    ray.shutdown()


@pytest.fixture
def run(tmp_path, monkeypatch):
    log = tmp_path / "log"
    cfg = ExperimentConfig.model_validate({
        "name": "t", "paths": {"root": str(tmp_path)}, "dataset": {"runs": ["a", "b"]},
        "generation": {"conditions": [{"name": "fog", "prompt": "f"}, {"name": "snow", "prompt": "s"}], "seeds": [1, 2]}})

    def go(lose=0, bad_clip=None, slow_clip=None):
        log.write_text("")
        fake = FakeServe(log, lose)

        def prepare_clip(row):
            time.sleep(5 if row["clip_id"] == slow_clip else 0)
            fake.note(f"prepared {row['clip_id']}")
            bad = row["clip_id"] == bad_clip
            return {**row, "status": "error" if bad else "ok", "error": "bad frame" if bad else "",
                    "clip_sha256": row["clip_id"], "prep_hash": "p", "clip_path": "/c", "control_path": "/e",
                    "model_input_frames": 93, "model_input_width": 4, "model_input_height": 4, "model_input_fps": 16.0}

        def plan_clips(r):
            return [{"run_id": r["run_id"], "clip_index": i, "clip_id": f"{r['run_id']}{i}"} for i in range(5)]

        for name, value in {"serve": fake, "prepare_clip": prepare_clip, "plan_clips": plan_clips,
                            "engine_settings": lambda *a, **k: {},
                            "compute_output_metrics": lambda rec: {"edge_f1": 0.5}}.items():
            monkeypatch.setattr(pipeline, name, value)
        pipeline.run_pipeline(cfg, str(tmp_path / "out"), max_gpus=4)
        return [line.split(" ", 1) for line in log.read_text().splitlines()]

    go.results = lambda: pd.read_parquet(tmp_path / "out" / "results")
    return go


def generated(log): return [what.split()[1] for _, what in log if what.startswith("generate")]


def test_streams_every_clip_and_survives_lost_gpus(run):
    log = run(lose=3, slow_clip="b4")
    df = run.results()
    assert sorted(df.clip_id) == sorted(f"{r}{i}" for r in "ab" for i in range(5))
    assert all(len(o) == 4 and all(v["edge_f1"] == 0.5 for v in o) for o in df.outputs)
    assert len(generated(log)) == 40 + 3                      # 10 clips x 4 variants, 3 resent
    events = [what for _, what in log]
    assert events.index("generate a0") < events.index("prepared b4")  # did not wait for the slowest clip
    assert events[0] == "deploy" and events[-1] == "delete"


def test_rerun_only_does_what_is_missing(run):
    run(bad_clip="a1")                                        # skipped, so not checkpointed
    assert len(run.results()) == 9
    assert generated(run()) == ["a1"] * 4                     # only the failed clip runs again
    assert len(run.results()) == 10
    assert generated(run()) == []


def test_losing_every_replica_fails_and_releases_gpus(run):
    with pytest.raises(Exception, match="lost 5 replicas"):
        run(lose=10_000)
