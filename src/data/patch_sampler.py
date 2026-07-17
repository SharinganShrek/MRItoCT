"""Foreground / bone / boundary-aware 3D patch sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch


@dataclass
class PatchSampleWeights:
    foreground: float = 0.4
    bone: float = 0.3
    boundary: float = 0.2
    random: float = 0.1

    def normalized(self) -> "PatchSampleWeights":
        s = self.foreground + self.bone + self.boundary + self.random
        if s <= 0:
            raise ValueError("Patch sample weights must sum to > 0")
        return PatchSampleWeights(
            foreground=self.foreground / s,
            bone=self.bone / s,
            boundary=self.boundary / s,
            random=self.random / s,
        )


class PatchSampler3D:
    """Sample ``[C,D,H,W]`` patches from full volumes ``[D,H,W]`` or ``[C,D,H,W]``."""

    def __init__(
        self,
        patch_size: Sequence[int],
        bone_threshold_hu: float = 300.0,
        weights: Optional[PatchSampleWeights] = None,
        air_threshold_hu: float = -500.0,
    ) -> None:
        if len(patch_size) != 3:
            raise ValueError("patch_size must be (D, H, W)")
        self.patch_size = tuple(int(x) for x in patch_size)
        self.bone_threshold_hu = float(bone_threshold_hu)
        self.air_threshold_hu = float(air_threshold_hu)
        self.weights = (weights or PatchSampleWeights()).normalized()

    def _ensure_5d_like(self, vol: torch.Tensor) -> torch.Tensor:
        if vol.ndim == 3:
            return vol.unsqueeze(0)
        if vol.ndim == 4:
            return vol
        raise ValueError(f"Expected 3D or 4D volume, got {tuple(vol.shape)}")

    def _valid_origin_range(self, shape_dhw: Sequence[int]) -> Tuple[int, int, int]:
        d, h, w = self.patch_size
        D, H, W = [int(x) for x in shape_dhw]
        if D < d or H < h or W < w:
            raise ValueError(
                f"Volume {tuple(shape_dhw)} smaller than patch {self.patch_size}. "
                "Pad volumes during preprocessing or reduce patch_size."
            )
        return D - d + 1, H - h + 1, W - w + 1

    def _random_origin(self, shape_dhw: Sequence[int]) -> Tuple[int, int, int]:
        rd, rh, rw = self._valid_origin_range(shape_dhw)
        z = int(torch.randint(0, rd, (1,)).item())
        y = int(torch.randint(0, rh, (1,)).item())
        x = int(torch.randint(0, rw, (1,)).item())
        return z, y, x

    def _sample_from_mask(
        self,
        mask: torch.Tensor,
        shape_dhw: Sequence[int],
        max_tries: int = 50,
    ) -> Tuple[int, int, int]:
        """Sample patch origin such that patch overlaps mask; fallback to random."""
        d, h, w = self.patch_size
        # erode mask conceptually by requiring a positive voxel that can be patch center-ish
        coords = torch.nonzero(mask > 0.5, as_tuple=False)
        if coords.numel() == 0:
            return self._random_origin(shape_dhw)
        rd, rh, rw = self._valid_origin_range(shape_dhw)
        for _ in range(max_tries):
            idx = int(torch.randint(0, coords.shape[0], (1,)).item())
            cz, cy, cx = (int(v) for v in coords[idx].tolist())
            z0 = max(0, min(cz - d // 2, rd - 1))
            y0 = max(0, min(cy - h // 2, rh - 1))
            x0 = max(0, min(cx - w // 2, rw - 1))
            return z0, y0, x0
        return self._random_origin(shape_dhw)

    def choose_mode(self) -> str:
        r = float(torch.rand(1).item())
        w = self.weights
        if r < w.foreground:
            return "foreground"
        r -= w.foreground
        if r < w.bone:
            return "bone"
        r -= w.bone
        if r < w.boundary:
            return "boundary"
        return "random"

    def sample_origin(
        self,
        foreground: torch.Tensor,
        ct_hu: torch.Tensor,
        mode: Optional[str] = None,
    ) -> Tuple[int, int, int]:
        fg = self._ensure_5d_like(foreground)[0]
        ct = self._ensure_5d_like(ct_hu)[0]
        shape = tuple(int(s) for s in fg.shape)
        mode = mode or self.choose_mode()
        if mode == "random":
            return self._random_origin(shape)
        if mode == "foreground":
            return self._sample_from_mask(fg, shape)
        if mode == "bone":
            bone = (ct > self.bone_threshold_hu).float() * fg
            return self._sample_from_mask(bone, shape)
        if mode == "boundary":
            # air-tissue boundary: near air threshold inside foreground
            air = ct < self.air_threshold_hu
            tissue = (ct >= self.air_threshold_hu) & (fg > 0.5)
            # approximate boundary by dilating air into tissue via max-pool
            air_u = air.float().unsqueeze(0).unsqueeze(0)
            dil = torch.nn.functional.max_pool3d(air_u, kernel_size=3, stride=1, padding=1)[0, 0]
            boundary = (dil > 0.5) & tissue
            return self._sample_from_mask(boundary.float(), shape)
        raise ValueError(f"Unknown sampling mode: {mode}")

    def crop(
        self,
        volume: torch.Tensor,
        origin: Tuple[int, int, int],
    ) -> torch.Tensor:
        vol = self._ensure_5d_like(volume)
        z0, y0, x0 = origin
        d, h, w = self.patch_size
        patch = vol[:, z0 : z0 + d, y0 : y0 + h, x0 : x0 + w]
        if tuple(patch.shape[-3:]) != self.patch_size:
            raise RuntimeError(f"Crop produced {tuple(patch.shape)} expected *{self.patch_size}")
        return patch

    def sample_dict(
        self,
        volumes: Dict[str, torch.Tensor],
        mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Crop all volumes in *volumes* with a shared origin."""
        origin = self.sample_origin(volumes["foreground"], volumes["ct_hu"], mode=mode)
        out = {k: self.crop(v, origin) for k, v in volumes.items()}
        out["patch_origin"] = torch.tensor(origin, dtype=torch.long)
        return out
