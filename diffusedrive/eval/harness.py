"""Open-loop forecasting evaluation on the validation split."""

import time

import numpy as np
import torch
from tqdm import tqdm

from diffusedrive.config import load_config
from diffusedrive.data import build_dataset, collate_batch
from diffusedrive.models import build_model
from diffusedrive.train.loop import load_weights

from .metrics import bootstrap_ci, collision_rate

INPUTS = ("agent_hist", "agent_hist_mask", "agent_type", "map_polylines", "map_mask")


def constant_velocity(batch: dict, K: int, T_fut: int, dt: float = 0.1) -> torch.Tensor:
    """Keep every agent's last observed speed and heading. [B, K, A, T_fut, 2]"""
    hist = batch["agent_hist"]
    velocity = hist[:, :, -1, 2:4] * hist[:, :, -1, 4:5]
    steps = torch.arange(1, T_fut + 1, device=hist.device) * dt
    pred = hist[:, :, -1, None, :2] + velocity[:, :, None] * steps[:, None]
    return pred.unsqueeze(1).expand(-1, K, -1, -1, -1)


def predict(model, batch: dict, K: int, num_steps: int, eta: float = 0.0) -> torch.Tensor:
    inputs = [batch[k] for k in INPUTS]
    if hasattr(model, "sample_k"):
        return model.sample_k(*inputs, K=K, num_steps=num_steps, eta=eta)[0]
    return model.sample(*inputs, K=K)[0]


def scene_metrics(
    pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, ego: int, threshold: float = 2.0
) -> dict:
    """Metrics of one scene. pred: [K, A, T, 2], gt: [A, T, 2], mask: [A, T].

    ``minADE_k``, ``minFDE_k`` and ``miss_rate`` are for the target agent, as in the Argoverse 2
    benchmark: the best sample is the one with the lowest final error. ``joint_*`` pick one
    sample for the whole scene and average over all agents that have a full future.
    """
    error = np.linalg.norm(pred - gt[None], axis=-1)  # [K, A, T]
    out = {}
    if mask[ego].all():
        best = error[:, ego, -1].argmin()
        out["minADE_k"] = error[best, ego].mean()
        out["minFDE_k"] = error[best, ego, -1]
        out["miss_rate"] = float(error[best, ego, -1] > threshold)
    full = mask.all(axis=1)
    if full.any():
        joint_fde = error[:, full, -1].mean(axis=1)
        out["joint_minADE_k"] = error[joint_fde.argmin()][full].mean()
        out["joint_minFDE_k"] = joint_fde.min()
        out["collision_rate"] = collision_rate(pred[:, full])
        out["collision_rate_ground_truth"] = collision_rate(gt[None, full])
    return out


def evaluate(
    ckpt_path: str | None,
    cfg_path: str,
    K: int = 6,
    num_steps: int = 50,
    seed: int = 0,
    device: str | None = None,
    model_name: str | None = None,
    eta: float = 0.0,
    time_position: bool = False,
) -> dict:
    """Metrics with 95% bootstrap intervals over scenes. ``model_name="cv"`` needs no weights."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = load_config(cfg_path)
    cfg.model.model = model_name or cfg.model.model
    cfg.model.time_position |= time_position
    model = None
    if cfg.model.model != "cv":
        model = build_model(cfg).to(device).eval()
        load_weights(model, ckpt_path, device)

    loader = torch.utils.data.DataLoader(
        build_dataset(cfg.data, "val"),
        batch_size=cfg.data.batch_size,
        collate_fn=collate_batch,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )
    rows, seconds = [], 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            start = time.perf_counter()
            if model is None:
                samples = constant_velocity(batch, K, cfg.data.T_fut)
            else:
                samples = predict(model, batch, K, num_steps, eta)
            samples = samples.cpu().numpy()  # also waits for the GPU
            seconds += time.perf_counter() - start
            gt, mask = batch["agent_fut"].cpu().numpy(), batch["agent_fut_mask"].cpu().numpy()
            for b in range(len(samples)):
                rows.append(scene_metrics(samples[b], gt[b], mask[b], int(batch["ego_index"][b])))

    result = {}
    for name in sorted({k for row in rows for k in row}):
        values = np.array([row[name] for row in rows if name in row])
        _, low, high = bootstrap_ci(values)
        result[name] = {"mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}
        result[name]["scenes"] = len(values)
    result["scenes_per_second"] = {"mean": len(rows) / seconds}
    return result
