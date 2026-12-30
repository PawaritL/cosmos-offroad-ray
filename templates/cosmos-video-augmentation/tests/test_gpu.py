"""End-to-end tests on real GPUs: lost nodes, interrupted runs, autoscaling and the online app.

They need prepared data and a cluster that can run two 1-GPU nodes, and take about an hour, so they only
run on request, from the template folder:
    OFFROAD_GPU_TESTS=1 pytest tests/test_gpu.py
"""
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import pytest
import yaml

if os.environ.get("OFFROAD_GPU_TESTS") != "1":
    pytest.skip("set OFFROAD_GPU_TESTS=1 to run on GPUs", allow_module_level=True)

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import ray  # noqa: E402
from ray import serve  # noqa: E402
from ray.util.state import list_actors  # noqa: E402

from offroad_ray.config import load_config  # noqa: E402
from offroad_ray.pipeline import APP  # noqa: E402
from offroad_ray.video_io import probe  # noqa: E402

TIMEOUT_S = 1800


@pytest.fixture(scope="module", autouse=True)
def cluster():
    ray.init(address="auto", log_to_driver=False)
    yield
    ray.shutdown()


class Run:
    """One pipeline run of ``clips`` x 4 conditions, started like a user would."""

    def __init__(self, folder: Path, clips: int):
        config = yaml.safe_load((HERE / "configs/main.yaml").read_text())
        config.update(name="gpu_tests", max_clips=clips)
        config["generation"].update(seeds=[101], conditions_file=str(HERE / "configs/conditions.yaml"))
        self.config, self.videos = folder / "config.yaml", clips * 4
        self.config.write_text(yaml.safe_dump(config))
        self.namespace = f"{folder.name}-{int(time.time())}"
        self.out = Path(load_config(self.config).paths.runs_dir) / "gpu_tests" / self.namespace

    def start(self) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-m", "offroad_ray.cli", "pipeline", str(self.config),
                                 "--namespace", self.namespace], cwd=HERE)

    def results(self) -> pd.DataFrame:
        files = list((self.out / "results").glob("*.parquet"))
        return pd.concat(map(pd.read_parquet, files)) if files else pd.DataFrame()

    def saved(self) -> dict:
        return {path: os.path.getmtime(path) for path in self.results().get("output_path", [])}

    def check(self):
        """Every video is there once, complete and scored, and nothing else is left behind."""
        df = self.results()
        assert len(df) == df.video_id.nunique() == self.videos
        assert df.edge_f1.notna().all()
        for path in df.output_path:
            video = probe(path)
            assert (video["width"], video["height"], video["frames"]) == (1024, 544, 93)
        assert len(list((self.out / "outputs").iterdir())) == self.videos
        assert not (self.out / ".attempts").exists()


@pytest.fixture
def new_run(tmp_path):
    return lambda clips: Run(tmp_path, clips)


def wait_for(condition, process: subprocess.Popen):
    deadline = time.time() + TIMEOUT_S
    while not condition():
        assert process.poll() is None, "the process ended early"
        assert time.time() < deadline, "timed out"
        time.sleep(2)


def running_replicas() -> int:
    app = serve.status().applications.get(APP)
    return app.deployments["CosmosGenerator"].replica_states.get("RUNNING", 0) if app and app.deployments else 0


def kill_gpu_nodes(count: int):
    """Take nodes away without warning, as a preemption would."""
    @ray.remote(num_cpus=0, max_retries=0)
    def kill_ray():
        subprocess.run(["pkill", "-9", "-x", "raylet"])

    replicas = [a for a in list_actors(filters=[("state", "=", "ALIVE")], limit=1000)
                if a.class_name.startswith(f"ServeReplica:{APP}")]
    nodes = sorted({a.node_id for a in replicas})[:count]
    assert len(nodes) == count
    for node in nodes:
        kill_ray.options(label_selector={"ray.io/node-id": node}).remote()
    alive = lambda: {n["NodeID"] for n in ray.nodes() if n["Alive"]}  # noqa: E731
    while alive() & set(nodes):
        time.sleep(1)


@pytest.mark.parametrize("lost", [1, 2])
def test_same_run_continues_after_losing_gpu_nodes(new_run, lost):
    run = new_run(clips=4)
    process = run.start()
    wait_for(lambda: running_replicas() == 2, process)
    time.sleep(15)                                            # both GPUs are now in the middle of a video
    kill_gpu_nodes(lost)
    assert len(run.saved()) < run.videos
    assert process.wait(TIMEOUT_S) == 0                       # the same process: no restart
    run.check()


def test_rerun_after_being_killed_keeps_saved_videos(new_run):
    run = new_run(clips=2)
    kept = {}
    for how, videos in ((signal.SIGKILL, 2), (signal.SIGTERM, 4)):
        process = run.start()
        wait_for(lambda: len(run.saved()) >= videos, process)
        process.send_signal(how)
        process.wait(TIMEOUT_S)
        kept |= run.saved()
    assert run.start().wait(TIMEOUT_S) == 0
    assert kept.items() <= run.saved().items()                # not generated again
    run.check()


def test_24_videos_scale_up_to_two_gpus(new_run):
    run = new_run(clips=6)
    leftover = run.out / ".attempts" / "unfinished"
    leftover.mkdir(parents=True)                              # check() expects it to be cleaned up
    process = run.start()
    wait_for(lambda: running_replicas() == 2, process)
    assert process.wait(TIMEOUT_S) == 0
    run.check()


def test_online_app():
    app = subprocess.Popen(["serve", "run", "serve_app:app"], cwd=HERE,
                           env={**os.environ, "USE_GPUS": "1", "PAINT_REPLICAS": "2"})

    def ready():
        try:
            return urllib.request.urlopen("http://localhost:8000/api/scenes", timeout=10).status == 200
        except OSError:
            return False

    try:
        wait_for(ready, app)
        for _ in range(2):
            subprocess.run([sys.executable, "scripts/ping_service.py", "2"], cwd=HERE, check=True)
    finally:
        app.kill()
        serve.delete("default")                               # release the GPUs
