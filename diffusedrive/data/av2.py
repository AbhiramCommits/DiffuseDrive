"""Argoverse 2 motion forecasting: stream the official tar files, cache, and load.

``python scripts/prepare_av2.py --split val --limit 5000 --root data/av2`` reads the public
tar from S3 and stops after ``limit`` scenarios, so the 51 GB training tar need not be stored.
Each scenario becomes one small ``.npz`` in world coordinates.

Dataset: https://www.argoverse.org/av2.html (CC BY-NC-SA 4.0, not redistributed here).
"""

import io
import json
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict

import numpy as np
from torch.utils.data import Dataset

from .schema import normalize_scene

URL = "https://argoverse.s3.amazonaws.com/datasets/av2/tars/motion-forecasting/{split}.tar"
TOTAL_STEPS = 110  # 11 s at 10 Hz: 5 s observed, 6 s future
OBSERVED = 50
AGENT_TYPES = {
    "vehicle": 0,
    "bus": 0,
    "motorcyclist": 2,
    "cyclist": 2,
    "riderless_bicycle": 2,
    "pedestrian": 1,
}
POLYLINE_POINTS = 10


def _resample(points: np.ndarray, n: int) -> np.ndarray:
    """``n`` points evenly spaced along a polyline."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, points[:, d]) for d in range(2)], axis=1)


def _xy(points: list) -> np.ndarray:
    return np.array([[p["x"], p["y"]] for p in points], dtype=np.float64)


def convert_scenario(parquet: bytes, map_json: bytes) -> Dict[str, np.ndarray]:
    """One scenario as arrays. Only agents seen at the last observed step are kept."""
    import pandas as pd

    df = pd.read_parquet(io.BytesIO(parquet))
    df = df[df.object_type.isin(list(AGENT_TYPES))]
    now = df[df.timestep == OBSERVED - 1]
    ids = {track: i for i, track in enumerate(now.track_id)}
    df = df[df.track_id.isin(list(ids))]

    states = np.zeros((len(ids), TOTAL_STEPS, 4), dtype=np.float32)  # cos, sin, speed
    positions = np.zeros((len(ids), TOTAL_STEPS, 2), dtype=np.float64)
    valid = np.zeros((len(ids), TOTAL_STEPS), dtype=bool)
    a, t = df.track_id.map(ids).to_numpy(), df.timestep.to_numpy()
    positions[a, t] = df[["position_x", "position_y"]].to_numpy()
    heading = df.heading.to_numpy()
    states[a, t, 0], states[a, t, 1] = np.cos(heading), np.sin(heading)
    states[a, t, 2] = np.hypot(df.velocity_x, df.velocity_y)
    valid[a, t] = True

    data = json.loads(map_json)
    lanes = [_xy(lane["centerline"]) for lane in data["lane_segments"].values()]
    lanes = [_resample(p, POLYLINE_POINTS) for p in lanes if len(p) > 1]
    areas = [_xy(area["area_boundary"]) for area in data["drivable_areas"].values()]
    return {
        "positions": positions,
        "states": states[..., :3],
        "valid": valid,
        "types": np.array([AGENT_TYPES[o] for o in now.object_type], dtype=np.int64),
        "focal": np.int64(ids[df.focal_track_id.iloc[0]]),
        "av": np.int64(ids["AV"]),
        "lanes": np.array(lanes, dtype=np.float64).reshape(-1, POLYLINE_POINTS, 2),
        "area_points": np.concatenate(areas) if areas else np.zeros((0, 2)),
        "area_sizes": np.array([len(x) for x in areas], dtype=np.int64),
    }


def _write(path: str, parquet: bytes, map_json: bytes) -> None:
    np.savez(path, **convert_scenario(parquet, map_json))


def prepare(split: str, limit: int, root: Path, workers: int = 8, url: str | None = None) -> int:
    """Stream the split's tar and cache its first ``limit`` scenarios."""
    out = root / split
    out.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Dict[str, bytes]] = {}
    jobs: list = []
    count = 0
    with (
        urllib.request.urlopen(url or URL.format(split=split)) as stream,
        tarfile.open(fileobj=stream, mode="r|") as tar,
        ProcessPoolExecutor(workers) as pool,
    ):
        for member in tar:
            if not member.isfile() or not member.name.endswith((".parquet", ".json")):
                continue
            scene = Path(member.name).parent.name
            data = files.setdefault(scene, {})
            data["parquet" if member.name.endswith(".parquet") else "json"] = tar.extractfile(
                member
            ).read()
            if len(data) < 2:
                continue
            files.pop(scene)
            jobs.append(
                pool.submit(_write, str(out / f"{scene}.npz"), data["parquet"], data["json"])
            )
            count += 1
            if len(jobs) >= 512:  # bounds memory and surfaces errors early
                for job in jobs:
                    job.result()
                jobs.clear()
                print(f"[av2] {split}: {count} scenarios", flush=True)
            if count >= limit:
                break
        for job in jobs:
            job.result()
    return count


class Argoverse2Dataset(Dataset):
    """Cached scenarios in the canonical schema.

    ``center`` picks the agent whose frame is used and which ``ego_index`` points to: ``focal``
    (the benchmark's target agent), ``av`` (the recording vehicle, for planning) or ``mixed``
    (alternates between them, for training one model that serves both).
    """

    def __init__(
        self,
        data_root: str,
        num_scenes: int = 100,
        T_hist: int = OBSERVED,
        T_fut: int = TOTAL_STEPS - OBSERVED,
        split: str = "train",
        center: str = "focal",
        max_agents: int = 32,
        max_polylines: int = 128,
    ):
        if T_hist > OBSERVED or T_fut > TOTAL_STEPS - OBSERVED:
            raise ValueError("Argoverse 2 has 50 observed and 60 future steps")
        if center not in ("focal", "av", "mixed"):
            raise ValueError(f"unknown center: {center}")
        self.paths = sorted((Path(data_root) / split).glob("*.npz"))[:num_scenes]
        if not self.paths:
            raise FileNotFoundError(
                f"no cached scenarios in {Path(data_root) / split}; "
                f"run python scripts/prepare_av2.py --split {split}"
            )
        self.T_hist, self.T_fut, self.center = T_hist, T_fut, center
        self.max_agents, self.max_polylines = max_agents, max_polylines

    def __len__(self) -> int:
        return len(self.paths)

    def raw(self, idx: int) -> Dict[str, np.ndarray]:
        """The cached scenario, in world coordinates."""
        with np.load(self.paths[idx]) as data:
            return {k: data[k] for k in data.files}

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        center = self.center
        if center == "mixed":
            center = ("focal", "av")[np.random.randint(2)]
        data = self.raw(idx)
        return self.make_sample(data, int(data[center]), self.paths[idx].stem)

    def make_sample(
        self, data: Dict[str, np.ndarray], center: int, scene_id: str, now: int = OBSERVED
    ) -> Dict[str, Any]:
        """Model input at step ``now`` (the first future step)."""
        origin = data["positions"][center, now - 1]
        present = data["valid"][:, now - 1]
        dist = np.linalg.norm(data["positions"][:, now - 1] - origin, axis=1)
        order = np.argsort(np.where(present, dist, np.inf))[: self.max_agents]
        keep = order[present[order]]  # the centre agent comes first

        hist = slice(now - self.T_hist, now)
        end = min(now + self.T_fut, TOTAL_STEPS)
        n, steps = len(keep), end - now
        # Subtract the origin before going to float32: city coordinates are in the thousands.
        pos = data["positions"][keep] - origin
        hist_mask = data["valid"][keep, hist]
        fut_mask = np.zeros((n, self.T_fut), dtype=bool)
        fut_mask[:, :steps] = data["valid"][keep, now:end]
        fut = np.zeros((n, self.T_fut, 2))
        fut[:, :steps] = pos[:, now:end]

        lanes = data["lanes"] - origin
        near = np.argsort(np.linalg.norm(lanes, axis=2).min(axis=1))[: self.max_polylines]
        lanes = lanes[near]
        delta = np.zeros_like(lanes)
        delta[:, 1:] = np.diff(lanes, axis=1)

        sample = {
            "agent_hist": np.concatenate([pos[:, hist], data["states"][keep, hist]], axis=2),
            "agent_hist_mask": hist_mask,
            "agent_fut": fut,
            "agent_fut_mask": fut_mask,
            "agent_type": data["types"][keep],
            "map_polylines": np.concatenate([lanes, delta], axis=2),
            "map_mask": np.ones(lanes.shape[:2], dtype=bool),
            "ego_index": 0,
            "scene_id": scene_id,
        }
        sample = normalize_scene(sample)
        # Steps without a detection must not carry the shifted zero position.
        sample["agent_hist"][~hist_mask] = 0.0
        sample["agent_fut"][~fut_mask] = 0.0
        return sample

