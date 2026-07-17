from __future__ import annotations

import numpy as np
import torch

from src.utils.nifti import (
    ct_hu_to_normalized,
    ct_normalized_to_hu,
    nifti_xyz_to_tensor_dhw,
    save_nifti,
    tensor_dhw_to_nifti_xyz,
    load_nifti,
)


def test_nifti_roundtrip_affine(tmp_path):
    data = np.random.randn(16, 20, 12).astype(np.float32)
    affine = np.diag([1.2, 1.1, 1.5, 1.0]).astype(np.float64)
    path = tmp_path / "t.nii.gz"
    save_nifti(data, path, affine)
    vol = load_nifti(path)
    assert vol.shape == data.shape
    assert np.allclose(vol.affine, affine)
    assert np.allclose(vol.data, data, atol=1e-5)


def test_xyz_dhw_conversion():
    arr = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    t = nifti_xyz_to_tensor_dhw(arr)
    assert tuple(t.shape) == (4, 3, 2)
    back = tensor_dhw_to_nifti_xyz(t)
    assert np.allclose(back, arr)


def test_ct_normalize_inverse():
    hu = torch.tensor([-1000.0, 500.0, 2000.0])
    norm = ct_hu_to_normalized(hu, -1000.0, 2000.0)
    assert torch.allclose(norm, torch.tensor([-1.0, 0.0, 1.0]), atol=1e-5)
    back = ct_normalized_to_hu(norm, -1000.0, 2000.0)
    assert torch.allclose(back, hu, atol=1e-4)
