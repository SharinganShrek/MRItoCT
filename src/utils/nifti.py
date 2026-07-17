"""NIfTI I/O and array/tensor layout conversions.

Canonical conventions used throughout this project
-------------------------------------------------
* NIfTI spatial arrays are treated as ``(X, Y, Z)`` in RAS+ after reorientation.
* PyTorch tensors for the model are ``[B, C, D, H, W]`` where:
    - D corresponds to Z (depth / superior-inferior after RAS)
    - H corresponds to Y
    - W corresponds to X
* Conversion helpers below are the **only** place this mapping is defined.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import nibabel as nib
import numpy as np
import torch
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform


@dataclass
class NiftiVolume:
    """In-memory volume with geometry metadata."""

    data: np.ndarray  # (X, Y, Z) float32
    affine: np.ndarray  # (4, 4)
    header: nib.Nifti1Header
    path: Optional[Path] = None

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(int(s) for s in self.data.shape[:3])  # type: ignore[return-value]

    @property
    def spacing(self) -> Tuple[float, float, float]:
        zooms = self.header.get_zooms()[:3]
        return (float(zooms[0]), float(zooms[1]), float(zooms[2]))


def load_nifti(path: Union[str, Path], dtype: np.dtype = np.float32) -> NiftiVolume:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {path}")
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj).astype(dtype, copy=False)
    if data.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI, got shape {data.shape} for {path}")
    return NiftiVolume(data=data, affine=np.array(img.affine), header=img.header.copy(), path=path)


def save_nifti(
    data: np.ndarray,
    path: Union[str, Path],
    affine: np.ndarray,
    header: Optional[nib.Nifti1Header] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.ndim != 3:
        raise ValueError(f"save_nifti expects 3D array, got {data.shape}")
    img = nib.Nifti1Image(data.astype(np.float32, copy=False), affine, header=header)
    nib.save(img, str(path))


def reorient_to_ras(volume: NiftiVolume) -> NiftiVolume:
    """Reorient volume data and affine to RAS+."""
    img = nib.Nifti1Image(volume.data, volume.affine, header=volume.header)
    orig_ornt = io_orientation(img.affine)
    ras_ornt = axcodes2ornt(("R", "A", "S"))
    transform = ornt_transform(orig_ornt, ras_ornt)
    reoriented = img.as_reoriented(transform)
    return NiftiVolume(
        data=np.asanyarray(reoriented.dataobj).astype(np.float32, copy=False),
        affine=np.array(reoriented.affine),
        header=reoriented.header.copy(),
        path=volume.path,
    )


def nifti_xyz_to_tensor_dhw(arr: np.ndarray) -> torch.Tensor:
    """Convert NIfTI ``(X, Y, Z)`` array to tensor ``[D, H, W]`` = ``(Z, Y, X)``."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (X,Y,Z), got {arr.shape}")
    # (X,Y,Z) -> (Z,Y,X)
    return torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (2, 1, 0))))


def tensor_dhw_to_nifti_xyz(tensor: torch.Tensor) -> np.ndarray:
    """Convert tensor ``[D, H, W]`` or ``[C,D,H,W]`` / ``[B,C,D,H,W]`` to ``(X,Y,Z)``."""
    t = tensor.detach().cpu()
    while t.ndim > 3:
        if t.shape[0] != 1:
            raise ValueError(f"Cannot squeeze non-singleton leading dim in {tuple(t.shape)}")
        t = t.squeeze(0)
    arr = t.numpy()
    # (Z,Y,X) -> (X,Y,Z)
    return np.ascontiguousarray(np.transpose(arr, (2, 1, 0)))


def to_bcdhw(x: torch.Tensor) -> torch.Tensor:
    """Ensure tensor is ``[B, C, D, H, W]``."""
    if x.ndim == 3:
        return x.unsqueeze(0).unsqueeze(0)
    if x.ndim == 4:
        return x.unsqueeze(0)
    if x.ndim == 5:
        return x
    raise ValueError(f"Expected 3/4/5D tensor, got shape {tuple(x.shape)}")


def ct_hu_to_normalized(
    ct_hu: torch.Tensor,
    hu_min: float = -1000.0,
    hu_max: float = 2000.0,
) -> torch.Tensor:
    """Clip HU and map to ``[-1, 1]``."""
    if hu_max <= hu_min:
        raise ValueError(f"hu_max must be > hu_min, got [{hu_min}, {hu_max}]")
    clipped = torch.clamp(ct_hu, hu_min, hu_max)
    return 2.0 * (clipped - hu_min) / (hu_max - hu_min) - 1.0


def ct_normalized_to_hu(
    ct_norm: torch.Tensor,
    hu_min: float = -1000.0,
    hu_max: float = 2000.0,
) -> torch.Tensor:
    """Inverse of :func:`ct_hu_to_normalized`."""
    if hu_max <= hu_min:
        raise ValueError(f"hu_max must be > hu_min, got [{hu_min}, {hu_max}]")
    return (ct_norm + 1.0) * 0.5 * (hu_max - hu_min) + hu_min


# SynCT / JMI official denormalization used in run_inference.py:
#   output * 2047.5 + 1023.5  <=>  hu_min=-1024, hu_max=3071
SYNCT_HU_MIN = -1024.0
SYNCT_HU_MAX = 3071.0


def synct_normalized_to_hu(ct_norm: torch.Tensor) -> torch.Tensor:
    """Official SynCT JMI mapping from tanh output to HU."""
    return ct_norm * 2047.5 + 1023.5
