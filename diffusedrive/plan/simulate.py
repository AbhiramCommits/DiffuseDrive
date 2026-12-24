"""Closed-loop simulation on recorded Argoverse 2 scenes.

The ego vehicle starts where the recording vehicle was at the last observed step and is driven
by a planner for the remaining six seconds. Every ``replan`` steps the planner sees the last
five seconds, including the ego's own simulated motion, and its plan is followed exactly. Other
agents replay the recording and do not react to the ego.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.path import Path as Polygon
from tqdm import tqdm

from diffusedrive.config import load_config
from diffusedrive.data import build_dataset, collate_batch
from diffusedrive.data.av2 import OBSERVED, TOTAL_STEPS
from diffusedrive.eval.metrics import bootstrap_ci
from diffusedrive.models import build_model
from diffusedrive.train.loop import load_weights
from diffusedrive.utils.seed import set_seed

from .planner import BCPlanner, ConstantVelocityPlanner, SamplingPlanner

DT = 0.1
# The dataset has no box sizes: nominal (length, width) in metres per agent type.
SIZES = {0: (4.5, 1.9), 1: (0.7, 0.7), 2: (1.8, 0.7)}
INPUTS = ("agent_hist", "agent_hist_mask", "agent_type", "map_polylines", "map_mask")


def box(center: np.ndarray, heading: float, size: tuple) -> np.ndarray:
    """Corners of an oriented box, [4, 2]."""
    c, s = np.cos(heading), np.sin(heading)
    corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * np.array(size) / 2
    return corners @ np.array([[c, s], [-s, c]]) + center


def boxes_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating axis test for two rectangles given by their corners."""
    for edge in (a[1] - a[0], a[2] - a[1], b[1] - b[0], b[2] - b[1]):
        pa, pb = a @ edge, b @ edge
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


def drivable(points: np.ndarray, data: dict) -> np.ndarray:
    """Which points lie inside any drivable-area polygon."""
    inside = np.zeros(len(points), dtype=bool)
    start = 0
    for size in data["area_sizes"]:
        inside |= Polygon(data["area_points"][start : start + size]).contains_points(points)
        start += size
    return inside


def roll_out(planner, dataset, data: dict, use_goal: bool, replan: int = 5) -> dict:
    """Drive one scene. Returns ``data`` with the ego's future replaced by the simulated one."""
    ego = int(data["av"])
    data = {k: np.array(v) for k, v in data.items()}
    goal_world = data["positions"][ego, -1].copy()
    device = getattr(planner, "device", torch.device("cpu"))
    for now in range(OBSERVED, TOTAL_STEPS, replan):
        origin = data["positions"][ego, now - 1].copy()
        c, s = data["states"][ego, now - 1, :2]
        rotation = np.array([[c, s], [-s, c]])  # world -> ego is ``v @ rotation.T``
        batch = collate_batch([dataset.make_sample(data, ego, "", now)])
        kwargs = {"goal": (goal_world - origin) @ rotation.T} if use_goal else {}
        plan = planner.plan(*[batch[k].to(device) for k in INPUTS], ego_idx=0, **kwargs)
        plan = plan @ rotation + origin
        for i in range(min(replan, TOTAL_STEPS - now)):
            t = now + i
            step = plan[i] - data["positions"][ego, t - 1]
            distance = np.linalg.norm(step)
            data["positions"][ego, t] = plan[i]
            data["states"][ego, t] = data["states"][ego, t - 1]
            if distance > 0.05:  # a nearly stationary car keeps its heading
                data["states"][ego, t, :2] = step / distance
            data["states"][ego, t, 2] = distance / DT
            data["valid"][ego, t] = True
    return data


def score(driven: dict, recorded: dict) -> dict:
    """Safety, progress and comfort of the ego's simulated six seconds."""
    ego = int(driven["av"])
    pos, state = driven["positions"], driven["states"]
    heading = np.arctan2(state[..., 1], state[..., 0])
    out = {"collision": 0.0, "collision_not_from_behind": 0.0}
    start = OBSERVED - 1

    def overlaps(a: int, t: int) -> bool:
        ego_box = box(pos[ego, t], heading[ego, t], SIZES[0])
        return boxes_overlap(ego_box, box(pos[a, t], heading[a, t], SIZES[int(driven["types"][a])]))

    for a in range(len(pos)):
        # Nominal boxes can already touch at the start; those pairs are not counted.
        if a == ego or not driven["valid"][a, start] or overlaps(a, start):
            continue
        for t in range(OBSERVED, TOTAL_STEPS):
            if not driven["valid"][a, t] or np.linalg.norm(pos[a, t] - pos[ego, t]) > 6:
                continue
            if overlaps(a, t):
                out["collision"] = 1.0
                ahead = (pos[a, t] - pos[ego, t]) @ state[ego, t, :2]
                if ahead > -SIZES[0][0] / 2:  # otherwise a replayed car ran into the ego
                    out["collision_not_from_behind"] = 1.0
                break

    path = pos[ego, OBSERVED:]
    out["offroad"] = float(not drivable(path, driven).all())
    truth = recorded["positions"][ego]
    out["progress_m"] = float(np.linalg.norm(np.diff(pos[ego, start:], axis=0), axis=1).sum())
    out["final_distance_to_recording_m"] = float(np.linalg.norm(pos[ego, -1] - truth[-1]))
    # Start from two recorded steps so that a jump at the first plan is counted.
    velocity = np.diff(pos[ego, start - 2 :], axis=0) / DT
    accel = np.diff(velocity, axis=0) / DT
    jerk = np.diff(accel, axis=0) / DT
    out["rms_accel_mps2"] = float(np.sqrt((accel**2).sum(axis=1).mean()))
    out["rms_jerk_mps3"] = float(np.sqrt((jerk**2).sum(axis=1).mean()))
    return out


def simulate(planner, dataset, episodes: int, use_goal: bool = False, replan: int = 5) -> dict:
    """Mean and 95% bootstrap interval of each score. ``planner=None`` scores the recording."""
    rows = []
    for i in tqdm(range(min(episodes, len(dataset))), desc="Simulating"):
        data = dataset.raw(i)
        driven = data if planner is None else roll_out(planner, dataset, data, use_goal, replan)
        rows.append(score(driven, data))
    result = {"episodes": len(rows), "replan_steps": replan, "uses_goal": use_goal}
    for name in rows[0]:
        values = np.array([row[name] for row in rows])
        _, low, high = bootstrap_ci(values)
        result[name] = {"mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", choices=["recording", "cv", "bc", "diffusion"], required=True)
    parser.add_argument("--config", default="configs/av2_gpu.yaml")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--replan", type=int, default=5)
    parser.add_argument("--goal", action="store_true", help="give diffusion the recorded endpoint")
    parser.add_argument("--no-time-position", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(0)
    dataset = build_dataset(cfg.data, "val", center="av")
    planner = None
    if args.planner == "cv":
        planner = ConstantVelocityPlanner()
    elif args.planner != "recording":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg.model.model = args.planner
        cfg.model.time_position &= not args.no_time_position
        model = build_model(cfg).to(device).eval()
        load_weights(model, args.ckpt, device)
        planner = (BCPlanner if args.planner == "bc" else SamplingPlanner)(model)
    result = simulate(planner, dataset, args.episodes, args.goal, args.replan)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
