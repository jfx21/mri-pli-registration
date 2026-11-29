"""MRI 2D slice extraction, anatomical orientation alignment, masking, and normalization."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from .io_space import array_to_centered_sitk_2d


def load_mri_slice(
    nifti_path: Path,
    slice_index: int = 5,
    slice_axis: int = 2,
    rot90_k: int = 1,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Extract a 2D slice from a 3D MRI NIfTI volume, rotate it, and return (array_yx, spacing_xy_mm)."""
    img = nib.load(str(nifti_path))
    data = np.asanyarray(img.dataobj)
    zooms = [float(z) for z in img.header.get_zooms()[:3]]

    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim == 2:
        sl = np.asarray(data, dtype=np.float32)
        in_plane_zooms = (zooms[0], zooms[1])
    elif data.ndim == 3:
        sl = np.asarray(np.take(data, slice_index, axis=slice_axis), dtype=np.float32)
        remaining_axes = [ax for ax in range(3) if ax != slice_axis]
        in_plane_zooms = (zooms[remaining_axes[0]], zooms[remaining_axes[1]])
    else:
        raise ValueError(f"Unsupported MRI dimensionality: {data.shape}")

    if rot90_k % 4 != 0:
        sl = np.rot90(sl, k=rot90_k)

    # SimpleITK expects spacing as (col_spacing, row_spacing)
    if rot90_k % 2 == 1:
        spacing_xy = (in_plane_zooms[0], in_plane_zooms[1])
    else:
        spacing_xy = (in_plane_zooms[1], in_plane_zooms[0])

    return np.ascontiguousarray(sl), spacing_xy


def normalize_mri_slice(
    slice_2d: np.ndarray,
    mask_2d: np.ndarray | None = None,
    clip_range: tuple[float, float] | None = None,
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> np.ndarray:
    """Mask, optionally clip physical range (e.g. FA [0, 1]), and robust-normalize foreground to [0, 1]."""
    arr = np.nan_to_num(slice_2d.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)

    if mask_2d is not None:
        fg = mask_2d > 0
        arr[~fg] = 0.0
    else:
        fg = arr > 0

    if clip_range is not None:
        np.clip(arr, clip_range[0], clip_range[1], out=arr)

    fg_values = arr[fg]
    if fg_values.size == 0:
        return np.zeros_like(arr, dtype=np.float32)

    low, high = np.percentile(fg_values, [p_low, p_high])
    if high <= low:
        return np.zeros_like(arr, dtype=np.float32)

    out = np.zeros_like(arr, dtype=np.float32)
    out[fg] = np.clip((arr[fg] - low) / (high - low), 0.0, 1.0)
    return out


def preprocess_mri_modality(
    mri_path: Path,
    mask_path: Path | None = None,
    slice_index: int = 5,
    slice_axis: int = 2,
    rot90_k: int = 1,
    is_fa: bool = False,
) -> tuple[sitk.Image, sitk.Image | None]:
    """Run full 2D preprocessing for an MRI modality and return centered SimpleITK images (mri, mask)."""
    mri_slice, spacing_xy = load_mri_slice(
        mri_path,
        slice_index=slice_index,
        slice_axis=slice_axis,
        rot90_k=rot90_k,
    )

    mask_slice = None
    mask_sitk = None
    if mask_path is not None and mask_path.exists():
        raw_mask, _ = load_mri_slice(
            mask_path,
            slice_index=slice_index,
            slice_axis=slice_axis,
            rot90_k=rot90_k,
        )
        mask_slice = (raw_mask > 0).astype(np.uint8)
        mask_sitk = array_to_centered_sitk_2d(mask_slice, spacing_xy)

    clip_range = (0.0, 1.0) if is_fa else None
    norm_slice = normalize_mri_slice(mri_slice, mask_2d=mask_slice, clip_range=clip_range)
    mri_sitk = array_to_centered_sitk_2d(norm_slice, spacing_xy)
    return mri_sitk, mask_sitk
