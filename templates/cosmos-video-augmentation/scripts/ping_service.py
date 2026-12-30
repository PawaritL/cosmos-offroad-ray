"""End-to-end check of a running application, local or deployed as an Anyscale Service.

  SERVICE_URL=https://... SERVICE_TOKEN=... python scripts/ping_service.py [number of videos]

`anyscale service status -n cosmos-video-augmentation` shows the URL and the token.
"""
import os
import subprocess
import sys
import tempfile
import time

import requests

URL = os.environ.get("SERVICE_URL", "http://localhost:8000").rstrip("/")
COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 1

http = requests.Session()
if os.environ.get("SERVICE_TOKEN"):
    http.headers["Authorization"] = f"Bearer {os.environ['SERVICE_TOKEN']}"


def call(method: str, path: str, **kwargs) -> requests.Response:
    response = http.request(method, f"{URL}/{path}", timeout=60, **kwargs)
    response.raise_for_status()
    return response


assert "<html" in call("GET", "").text.lower()
info = call("GET", "api/scenes").json()
print(f"page ok, mode {info['mode']}, {info['replicas']} replicas, {len(info['scenes'])} scenes")

# On GPUs a new seed makes a new video. Replay mode only has the stored ones.
seed = int(time.time()) % 1_000_000 if info["mode"] == "gpu" else 101
request = {"prompt": info["presets"][0][2], "scenes": [s["scene_id"] for s in info["scenes"][:COUNT]], "seed": seed}
start = time.time()
jobs = call("POST", "api/paint", json=request).json()["jobs"]
while any(job["status"] in ("queued", "running") for job in jobs):
    assert time.time() - start < 1200, "no result after 20 minutes"
    time.sleep(2)
    jobs = [call("GET", f"api/jobs/{job['job_id']}").json() for job in jobs]

for job in jobs:
    assert job["status"] == "done", job["error"]
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(call("GET", job["video_url"]).content)
        f.flush()
        size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames", "-show_entries",
                               "stream=width,height,nb_read_frames", "-of", "csv=p=0", f.name],
                              check=True, capture_output=True, text=True).stdout.strip()
    print(f"{job['scene_id']}: {job['seconds']} s on the replica, width,height,frames = {size}")

again = call("POST", "api/paint", json=request).json()["jobs"]
assert info["mode"] != "gpu" or all(job["cached"] for job in again), "a repeated request was generated again"
print(f"all {len(jobs)} videos ok in {time.time() - start:.0f} s")
