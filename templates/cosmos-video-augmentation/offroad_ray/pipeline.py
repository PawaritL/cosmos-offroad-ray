"""Augment driving clips with one streaming Ray Data pipeline that calls Ray Serve.

    read clips -> prepare (CPU) -> generate (GPU, on Ray Serve) -> score (CPU) -> write

Ray Data streams clips through the stages and checkpoints finished ones, so rerunning the
same command resumes. Ray Serve owns the GPUs: it scales between 1 and ``max_gpus``
replicas, so the job keeps going when GPUs are taken away and grows when they return.
"""
import asyncio
import os
from contextlib import suppress
from pathlib import Path

import pandas as pd
import ray
from ray import serve
from ray.data.checkpoint import CheckpointConfig
from ray.exceptions import RayActorError

from offroad_ray.dataset.clips import spread_across_runs
from offroad_ray.inference.engine import ChildFailure, CosmosEngine
from offroad_ray.inference.requests import build_requests, engine_settings
from offroad_ray.preprocessing import plan_clips, prepare_clip, run_rows
from offroad_ray.quality.metrics import compute_output_metrics

APP = "cosmos"


# ---------------------------------------------------------------- Ray Serve
@serve.deployment(max_ongoing_requests=1, graceful_shutdown_timeout_s=900)
class CosmosGenerator:
    """One GPU with Cosmos loaded."""

    def __init__(self, settings: dict):
        self.engine = CosmosEngine(os.getpid(), settings)

    async def generate(self, request: dict) -> dict:
        try:
            return await asyncio.to_thread(self.engine.generate, request)
        except ChildFailure:
            os._exit(1)  # Cosmos crashed: exit, so Serve starts a fresh replica


# ----------------------------------------------------------------- Ray Data
def prepare(row: dict) -> dict:
    clip = prepare_clip(row)
    if clip["status"] != "ok":
        raise RuntimeError(f"{clip['clip_id']}: {clip['error']}")
    return clip


class GenerateOnServe:
    """Generates every variant (condition x seed) of a clip. Uses no GPU: it only waits on Serve."""

    def __init__(self, cfg, out_dir: str):
        self.cfg, self.out_dir = cfg, out_dir
        self.cosmos = serve.get_app_handle(APP)

    async def __call__(self, clip: dict) -> dict:
        requests = build_requests(self.cfg, clip, self.out_dir)
        clip["outputs"] = await asyncio.gather(*[self.generate(r) for r in requests])
        return clip

    async def generate(self, request: dict) -> dict:
        for _ in range(5):
            try:
                result = await self.cosmos.generate.remote(request)
            except RayActorError:
                continue  # the replica was lost, e.g. its node was preempted: try another one
            return {"condition": request["condition"], "seed": request["seed"], "status": result["status"],
                    "output_path": result.get("output_path") or ""}
        raise RuntimeError(f"{request['clip_id']}: lost 5 replicas in a row")


def score(clip: dict) -> dict:
    """Edge F1: how well each output keeps the structure of its source clip."""
    for i, out in enumerate(clip["outputs"]):
        metrics = compute_output_metrics({**out, "request_id": str(i), "clip_path": clip["clip_path"]})
        out["edge_f1"] = float(metrics.get("edge_f1", "nan"))
    return clip


def run_pipeline(cfg, out_dir: str, max_gpus: int) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # One row per clip (metadata only).
    clips = [c for run in run_rows(cfg) for c in plan_clips(run) if c["clip_index"] >= 0]
    clips = spread_across_runs(clips, cfg.max_clips or len(clips))
    pd.DataFrame(clips).to_parquet(out / "clips.parquet")

    ctx = ray.data.DataContext.get_current()
    ctx.checkpoint_config = CheckpointConfig(
        id_column="clip_id", checkpoint_path=str(out / "checkpoint"), delete_checkpoint_on_success=False)
    ctx.max_errored_blocks = len(clips) // 10  # skip up to 10% bad clips; the next run retries them

    variants = len(cfg.generation.conditions) * len(cfg.generation.seeds) * len(cfg.generation.control_weights)
    clips_in_flight = max_gpus // variants + 2  # keeps every GPU busy while one clip finishes
    this_node = {"ray.io/node-id": ray.get_runtime_context().get_node_id()}

    try:
        serve.run(
            CosmosGenerator.options(
                ray_actor_options={"num_gpus": 1, "num_cpus": cfg.serve.cpus_per_replica},
                autoscaling_config={"min_replicas": 1, "max_replicas": max_gpus, "target_ongoing_requests": 1},
            ).bind(engine_settings(cfg, out_dir, hf_offline=True)),
            name=APP, route_prefix=None)

        (ray.data.read_parquet(str(out / "clips.parquet"))
            .repartition(target_num_rows_per_block=1)  # stream clip by clip
            .map(prepare, num_cpus=2, concurrency=16)
            .map(GenerateOnServe, fn_constructor_args=(cfg, out_dir),
                 compute=ray.data.ActorPoolStrategy(size=1, max_tasks_in_flight_per_actor=clips_in_flight),
                 max_concurrency=clips_in_flight,
                 num_cpus=0, label_selector=this_node)  # not on a GPU node that may be preempted
            .map(score, num_cpus=2)
            .write_parquet(str(out / "results")))
    finally:
        with suppress(TimeoutError):  # a replica that is still loading takes longer to stop
            serve.delete(APP)  # release the GPUs

    done = len(pd.read_parquet(out / "results", columns=["clip_id"]))
    print(f"{done} of {len(clips)} clips finished -> {out / 'results'}")
