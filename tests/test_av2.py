"""Tests for the Argoverse 2 loader, evaluation masks and the closed-loop simulator.

They use a small made-up scenario in the dataset's file format, not real data.
"""

import io
import json
import tarfile

import numpy as np
import pytest
import torch

from diffusedrive.config import load_config
from diffusedrive.data import build_dataset, collate_batch
from diffusedrive.data.av2 import OBSERVED, TOTAL_STEPS, Argoverse2Dataset, prepare
from diffusedrive.data.schema import denormalize_scene, normalize_scene
from diffusedrive.eval.harness import constant_velocity, scene_metrics
from diffusedrive.models import build_model
from diffusedrive.plan.planner import ConstantVelocityPlanner
from diffusedrive.plan.simulate import box, boxes_overlap, drivable, roll_out, score, simulate

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

ORIGIN = np.array([5000.0, 2000.0])
HEADING = np.pi / 2  # everyone drives north


def _scenario(gap: float = 20.0) -> tuple[bytes, bytes]:
    """The AV at 10 m/s, a parked car ``gap`` metres ahead of it at the end, and a pedestrian."""
    rows = []

    def add(track, kind, t, xy, speed):
        rows.append(
            dict(track_id=track, object_type=kind, timestep=t, position_x=xy[0], position_y=xy[1])
            | dict(heading=HEADING, velocity_x=0.0, velocity_y=speed, focal_track_id="1")
        )

    for t in range(TOTAL_STEPS):
        add("AV", "vehicle", t, ORIGIN + [0, t * 1.0], 10.0)
        add("1", "vehicle", t, ORIGIN + [0, TOTAL_STEPS + gap], 0.0)
        if 40 <= t < 60:  # appears late and disappears early
            add("2", "pedestrian", t, ORIGIN + [5.0, 60.0], 0.0)
    line = [{"x": ORIGIN[0], "y": ORIGIN[1] + y, "z": 0} for y in range(0, 200, 20)]
    square = [(-4, -10), (4, -10), (4, 300), (-4, 300)]
    corners = [{"x": ORIGIN[0] + x, "y": ORIGIN[1] + y, "z": 0} for x, y in square]
    data = {
        "lane_segments": {"9": {"centerline": line}},
        "drivable_areas": {"7": {"area_boundary": corners}},
    }
    buffer = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buffer)
    return buffer.getvalue(), json.dumps(data).encode()


def _cache(tmp_path, gap: float = 20.0):
    tar_path = tmp_path / "val.tar"
    with tarfile.open(tar_path, "w") as tar:
        for name, content in zip(("scenario_a.parquet", "log_map_a.json"), _scenario(gap)):
            info = tarfile.TarInfo(f"val/a/{name}")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    assert prepare("val", 5, tmp_path, workers=1, url=tar_path.as_uri()) == 1
    return tmp_path


def test_sample_is_in_the_centre_agents_frame(tmp_path):
    ds = Argoverse2Dataset(str(_cache(tmp_path)), split="val", center="av")
    s = ds[0]
    assert s["ego_index"] == 0
    # The AV drives along +x of its own frame and is at the origin at the last observed step.
    np.testing.assert_allclose(s["agent_hist"][0, -1], [0, 0, 1, 0, 10], atol=1e-6)
    np.testing.assert_allclose(s["agent_hist"][0, 0, :2], [-(OBSERVED - 1), 0], atol=1e-6)
    np.testing.assert_allclose(s["agent_fut"][0, -1], [60, 0], atol=1e-6)
    np.testing.assert_allclose(s["map_polylines"][0, :, 1], 0, atol=1e-6)
    assert (s["map_polylines"][0, 1:, 2] > 0).all()


def test_missing_steps_are_masked_and_zero(tmp_path):
    ds = Argoverse2Dataset(str(_cache(tmp_path)), split="val", center="av")
    s = ds[0]
    ped = int(np.flatnonzero(s["agent_type"] == 1)[0])
    assert s["agent_hist_mask"][ped].sum() == 10 and s["agent_fut_mask"][ped].sum() == 10
    assert (s["agent_hist"][ped][~s["agent_hist_mask"][ped]] == 0).all()
    assert (s["agent_fut"][ped][~s["agent_fut_mask"][ped]] == 0).all()


def test_missing_cache_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_av2"):
        Argoverse2Dataset(str(tmp_path), split="val")


def test_normalize_round_trip():
    rng = np.random.default_rng(0)
    h = 0.7
    hist = np.concatenate([rng.normal(size=(2, 4, 2)), np.zeros((2, 4, 3))], axis=2)
    hist[..., 2], hist[..., 3] = np.cos(h), np.sin(h)
    fut = rng.normal(size=(2, 5, 2))
    sample = {
        "agent_hist": hist.copy(),
        "agent_fut": fut.copy(),
        "map_polylines": np.zeros((1, 3, 4)),
        "ego_index": 1,
    }
    sample = normalize_scene(sample)
    np.testing.assert_allclose(sample["agent_hist"][1, -1, :4], [0, 0, 1, 0], atol=1e-9)
    np.testing.assert_allclose(denormalize_scene(sample, sample["agent_fut"]), fut, atol=1e-9)


def test_train_and_val_scenes_differ():
    cfg = load_config("configs/small_cpu.yaml")
    train, val = build_dataset(cfg.data, "train"), build_dataset(cfg.data, "val")
    assert (len(train), len(val)) == (cfg.data.num_train_scenes, cfg.data.num_val_scenes)
    assert val.seed == train.seed + len(train)


def test_scene_metrics_ignore_masked_agents():
    gt = np.zeros((2, 4, 2))
    pred = np.zeros((3, 2, 4, 2))
    pred[:, 1] = 100.0  # wrong only for the agent without a full future
    mask = np.array([[True] * 4, [True, False, False, False]])
    m = scene_metrics(pred, gt, mask, ego=0)
    assert m["minADE_k"] == m["joint_minADE_k"] == m["miss_rate"] == 0.0


def test_constant_velocity_is_exact_for_constant_motion(tmp_path):
    ds = Argoverse2Dataset(str(_cache(tmp_path)), split="val", center="av")
    batch = collate_batch([ds[0]])
    pred = constant_velocity(batch, K=6, T_fut=60)
    np.testing.assert_allclose(pred[0, 0, 0], batch["agent_fut"][0, 0], atol=1e-3)


@pytest.mark.parametrize("name", ["diffusion", "bc", "mixture"])
def test_padding_does_not_change_the_loss(name, tmp_path):
    cfg = load_config("configs/small_cpu.yaml")
    cfg.data.T_fut, cfg.model.model, cfg.model.dropout = 60, name, 0.0
    ds = Argoverse2Dataset(str(_cache(tmp_path)), split="val", center="av")
    batch = collate_batch([ds[0]])
    keys = ["agent_hist", "agent_hist_mask", "agent_type", "map_polylines", "map_mask"]
    keys += ["agent_fut", "agent_fut_mask"]
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    padded = {
        k: torch.cat([batch[k], torch.zeros_like(batch[k])], dim=1) if k.startswith("agent") else batch[k]
        for k in keys
    }
    if name == "diffusion":
        # Noise depends on the batch shape, so compare the network output instead.
        x = torch.randn(1, 3, 60, 2)
        t = torch.tensor([5])
        a = model.denoiser(x, t, *model.encoder(*[batch[k] for k in keys[:5]]), torch.ones(1, 3).bool())
        mask = torch.tensor([[True] * 3 + [False] * 3])
        x2 = torch.cat([x, torch.randn(1, 3, 60, 2)], dim=1)
        b = model.denoiser(x2, t, *model.encoder(*[padded[k] for k in keys[:5]]), mask)[:, :3]
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-3)
    else:
        a, b = model(**{k: batch[k] for k in keys}), model(**padded)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_ddim_is_deterministic_and_k_samples_differ(tmp_path):
    cfg = load_config("configs/small_cpu.yaml")
    cfg.data.T_fut = 60
    ds = Argoverse2Dataset(str(_cache(tmp_path)), split="val", center="av")
    batch = collate_batch([ds[0]])
    inputs = [batch[k] for k in ("agent_hist", "agent_hist_mask", "agent_type", "map_polylines")]
    model = build_model(cfg).eval()
    runs = []
    for _ in range(2):
        torch.manual_seed(1)
        runs.append(model.sample_k(*inputs, batch["map_mask"], K=3, num_steps=4)[0])
    assert runs[0].shape == (1, 3, 3, 60, 2)
    torch.testing.assert_close(runs[0], runs[1])
    assert not torch.allclose(runs[0][:, 0], runs[0][:, 1])


def test_time_position_tells_future_steps_apart():
    cfg = load_config("configs/small_cpu.yaml")
    outputs = {}
    for flag in (False, True):
        cfg.model.time_position = flag
        torch.manual_seed(0)
        denoiser = build_model(cfg).eval().denoiser
        x = torch.zeros(1, 2, cfg.data.T_fut, 2)  # identical input at every future step
        cond = torch.zeros(1, cfg.model.d_model)
        outputs[flag] = denoiser(x, torch.tensor([3]), cond, torch.zeros(1, 2, cfg.model.d_model))
    assert outputs[False][0, 0].std(dim=0).max() < 1e-5
    assert outputs[True][0, 0].std(dim=0).max() > 1e-3


def test_box_overlap():
    a = box(np.zeros(2), 0.0, (4.0, 2.0))
    assert boxes_overlap(a, box(np.array([3.9, 0.0]), 0.0, (4.0, 2.0)))
    assert not boxes_overlap(a, box(np.array([4.1, 0.0]), 0.0, (4.0, 2.0)))
    # Side by side the boxes are clear until one of them turns across.
    assert not boxes_overlap(a, box(np.array([0.0, 2.5]), 0.0, (4.0, 2.0)))
    assert boxes_overlap(a, box(np.array([0.0, 2.5]), np.pi / 2, (4.0, 2.0)))


def test_closed_loop_reproduces_constant_motion(tmp_path):
    ds = Argoverse2Dataset(str(_cache(tmp_path)), split="val", center="av")
    data = ds.raw(0)
    driven = roll_out(ConstantVelocityPlanner(), ds, data, use_goal=False)
    ego = int(data["av"])
    np.testing.assert_allclose(driven["positions"][ego], data["positions"][ego], atol=1e-2)
    s = score(driven, data)
    assert s["collision"] == s["offroad"] == 0.0
    assert s["progress_m"] == pytest.approx(60.0, abs=0.05)


def test_closed_loop_detects_collision_and_leaving_the_road(tmp_path):
    ds = Argoverse2Dataset(str(_cache(tmp_path, gap=-10.0)), split="val", center="av")
    result = simulate(ConstantVelocityPlanner(), ds, episodes=1)
    assert result["collision"]["mean"] == result["collision_not_from_behind"]["mean"] == 1.0

    class Sideways:
        def plan(self, *args, **kwargs):
            return np.stack([np.arange(1, 11.0), np.arange(1, 11.0)], axis=1)

    data = ds.raw(0)
    assert score(roll_out(Sideways(), ds, data, use_goal=False), data)["offroad"] == 1.0
    assert drivable(ORIGIN[None] + 1.0, data).all()
