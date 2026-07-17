"""Paired MRI–CT datasets for patch training and full-volume inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from torch.utils.data import Dataset

from src.data.patch_sampler import PatchSampleWeights, PatchSampler3D
from src.data.split_manager import read_split_file
from src.data.transforms import augment_mri, maybe_flip_pair


class CachedVolumeDataset(Dataset):
    """Loads preprocessed ``volume.pt`` files for a patient ID list."""

    def __init__(
        self,
        patient_ids: Sequence[str],
        cache_dir: Union[str, Path],
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.patient_ids = list(patient_ids)
        missing = [p for p in self.patient_ids if not (self.cache_dir / p / "volume.pt").is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing preprocessed volumes for {missing[:5]}... "
                f"Run: python scripts/preprocess.py --config configs/preprocess.yaml"
            )

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        pid = self.patient_ids[index]
        data = torch.load(self.cache_dir / pid / "volume.pt", weights_only=False)
        # ensure [C,D,H,W]
        for key in ("mr", "ct_norm", "ct_hu", "foreground"):
            t = data[key]
            if t.ndim == 3:
                data[key] = t.unsqueeze(0)
        data["patient_id"] = pid
        if not torch.is_tensor(data.get("affine")):
            data["affine"] = torch.as_tensor(data["affine"], dtype=torch.float64)
        return data


class PatchTrainDataset(Dataset):
    """Patient-wise patch dataset: each item samples a random patch from a patient."""

    def __init__(
        self,
        patient_ids: Sequence[str],
        cache_dir: Union[str, Path],
        patch_size: Sequence[int],
        patches_per_volume: int = 8,
        augment: bool = True,
        bone_threshold_hu: float = 300.0,
        sample_weights: Optional[Dict[str, float]] = None,
        use_bone_aware_sampling: bool = True,
    ) -> None:
        self.base = CachedVolumeDataset(patient_ids, cache_dir)
        self.patches_per_volume = int(patches_per_volume)
        self.augment = augment
        weights = None
        if sample_weights is not None:
            weights = PatchSampleWeights(**sample_weights)
        if not use_bone_aware_sampling:
            weights = PatchSampleWeights(foreground=0.8, bone=0.0, boundary=0.0, random=0.2)
        self.sampler = PatchSampler3D(
            patch_size=patch_size,
            bone_threshold_hu=bone_threshold_hu,
            weights=weights,
        )

    def __len__(self) -> int:
        return len(self.base) * self.patches_per_volume

    def __getitem__(self, index: int) -> Dict[str, Any]:
        vol_idx = index % len(self.base)
        vol = self.base[vol_idx]
        cropped = self.sampler.sample_dict(
            {
                "mr": vol["mr"],
                "ct_norm": vol["ct_norm"],
                "ct_hu": vol["ct_hu"],
                "foreground": vol["foreground"],
            }
        )
        mr = cropped["mr"]
        ct_norm = cropped["ct_norm"]
        ct_hu = cropped["ct_hu"]
        fg = cropped["foreground"]
        if self.augment:
            flipped = maybe_flip_pair(mr, ct_norm, ct_hu, fg, p=0.5)
            mr = augment_mri(flipped["mr"], enabled=True)
            ct_norm = flipped["ct_norm"]
            ct_hu = flipped["ct_hu"]
            fg = flipped["foreground"]
        return {
            "mr": mr.float(),
            "ct_norm": ct_norm.float(),
            "ct_hu": ct_hu.float(),
            "foreground": fg.float(),
            "patient_id": vol["patient_id"],
            "patch_origin": cropped["patch_origin"],
        }


def build_train_dataset(config: Dict[str, Any]) -> PatchTrainDataset:
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    split_file = data_cfg.get("train_split")
    if split_file is None:
        n = int(config.get("experiment", {}).get("n_train", 5))
        split_file = f"splits/train_{n}.txt"
    ids = read_split_file(split_file)
    patch = data_cfg.get("patch_size", [192, 192, 24])
    # config patch_size is [H,W,D] or [D,H,W]? User wrote 192x192x24 as primary.
    # SynCT used (256,256,32) as H,W,D in MONAI which is typically (H,W,D) for spatial.
    # Our tensors are [D,H,W]. User said 192×192×24 — typically H×W×D for axial-thick.
    # SynCT RandSpatialCropd roi_size=(256, 256, 32) with LoadImaged → after AddChannel
    # MONAI uses (H,W,D) channel-first as (C,H,W,D) historically but recent is (C,D,H,W)...
    # Looking at train.py: roi_size=(256, 256, 32) - for 3D medical often (spatial_size).
    # We'll interpret config patch_size as [D, H, W] if depth is smallest, else [H, W, D].
    patch_dhw = _interpret_patch_size(patch)
    sw = data_cfg.get("patch_sample_weights", None)
    return PatchTrainDataset(
        patient_ids=ids,
        cache_dir=data_cfg.get("cache_dir", config.get("preprocessing", {}).get("cache_dir", "cache/preprocessed")),
        patch_size=patch_dhw,
        patches_per_volume=int(train_cfg.get("patches_per_volume", 8)),
        augment=bool(train_cfg.get("augment", True)),
        bone_threshold_hu=float(config.get("loss", {}).get("bone", {}).get("threshold_hu", 300.0)),
        sample_weights=sw,
        use_bone_aware_sampling=bool(train_cfg.get("bone_aware_sampling", True)),
    )


def build_full_volume_dataset(config: Dict[str, Any], split: str = "val") -> CachedVolumeDataset:
    data_cfg = config.get("data", {})
    if split == "val":
        split_file = data_cfg.get("val_split", "splits/val.txt")
    elif split == "test":
        split_file = data_cfg.get("test_split", "splits/test.txt")
    elif split.startswith("train"):
        split_file = data_cfg.get("train_split", f"splits/{split}.txt")
    else:
        split_file = split
    ids = read_split_file(split_file)
    cache = data_cfg.get("cache_dir", config.get("preprocessing", {}).get("cache_dir", "cache/preprocessed"))
    return CachedVolumeDataset(ids, cache)


def _interpret_patch_size(patch: Sequence[int]) -> List[int]:
    """Return ``[D, H, W]``.

    Accepts either ``[D,H,W]`` or ``[H,W,D]``. If the last value is the smallest
    and first two are equal (e.g. 192,192,24), treat as H,W,D → reorder to D,H,W.
    """
    a, b, c = [int(x) for x in patch]
    if a == b and c <= a:
        # [H, W, D] → [D, H, W]
        return [c, a, b]
    return [a, b, c]
