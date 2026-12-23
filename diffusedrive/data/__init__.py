"""Data loading and dataset building."""

from torch.utils.data import Dataset

from .av2 import Argoverse2Dataset
from .collate import collate_batch
from .synth import SynthDriveDataset
from .womd import WOMDScenarioDataset


def build_dataset(cfg, split: str = "train", center: str | None = None) -> Dataset:
    """Build the ``train`` or ``val`` dataset. The two never share scenes."""
    if split not in ("train", "val"):
        raise ValueError(f"unknown split: {split}")
    source = cfg.source.lower()
    num_scenes = cfg.num_train_scenes if split == "train" else cfg.num_val_scenes

    if source == "synth":
        return SynthDriveDataset(
            num_scenes=num_scenes,
            T_hist=cfg.T_hist,
            T_fut=cfg.T_fut,
            # Scene i uses seed + i, so validation starts after the last training scene.
            seed=cfg.synthetic_seed + (cfg.num_train_scenes if split == "val" else 0),
        )
    elif source == "womd":
        return WOMDScenarioDataset(
            data_root=cfg.data_root,
            num_scenes=num_scenes,
            T_hist=cfg.T_hist,
            T_fut=cfg.T_fut,
            split=split,
        )
    elif source == "av2":
        return Argoverse2Dataset(
            data_root=cfg.data_root,
            num_scenes=num_scenes,
            T_hist=cfg.T_hist,
            T_fut=cfg.T_fut,
            split=split,
            center=center or (cfg.train_center if split == "train" else cfg.val_center),
            max_agents=cfg.max_agents,
            max_polylines=cfg.max_polylines,
        )
    else:
        raise ValueError(f"Unknown data source: {source}")


__all__ = [
    "SynthDriveDataset",
    "WOMDScenarioDataset",
    "Argoverse2Dataset",
    "build_dataset",
    "collate_batch",
]
