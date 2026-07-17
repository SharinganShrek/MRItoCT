#!/usr/bin/env python
"""Create a tiny synthetic paired MRI–CT dataset for pipeline smoke tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


def make_pair(shape=(64, 64, 48)):
    zz, yy, xx = np.mgrid[0 : shape[2], 0 : shape[1], 0 : shape[0]]
    # note: we store as (X,Y,Z)
    x = np.linspace(-1, 1, shape[0])[None, None, :]
    y = np.linspace(-1, 1, shape[1])[None, :, None]
    z = np.linspace(-1, 1, shape[2])[:, None, None]
    # rebuild properly
    X = np.broadcast_to(np.linspace(-1, 1, shape[0]).reshape(shape[0], 1, 1), shape)
    Y = np.broadcast_to(np.linspace(-1, 1, shape[1]).reshape(1, shape[1], 1), shape)
    Z = np.broadcast_to(np.linspace(-1, 1, shape[2]).reshape(1, 1, shape[2]), shape)
    sphere = (X**2 + Y**2 + Z**2) < 0.45
    shell = ((X**2 + Y**2 + Z**2) < 0.55) & ~sphere
    mr = np.zeros(shape, np.float32)
    mr[sphere] = 0.8
    mr[shell] = 0.3
    mr += 0.05 * np.random.randn(*shape).astype(np.float32)
    ct = np.full(shape, -1000.0, np.float32)
    ct[sphere] = 40.0
    ct[shell] = 900.0  # bone-like
    ct += 5 * np.random.randn(*shape).astype(np.float32)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0] = affine[1, 1] = affine[2, 2] = 1.0
    return mr, ct, affine


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="toy_dataset")
    p.add_argument("--n", type=int, default=60)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        pid = f"patient_{i:03d}"
        d = out / pid
        d.mkdir(exist_ok=True)
        mr, ct, aff = make_pair()
        nib.save(nib.Nifti1Image(mr, aff), str(d / "mr.nii.gz"))
        nib.save(nib.Nifti1Image(ct, aff), str(d / "ct.nii.gz"))
    print(f"Wrote {args.n} pairs under {out}")


if __name__ == "__main__":
    main()
