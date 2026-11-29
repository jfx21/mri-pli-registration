"""Full-resolution PLI loading, memory-safe normalization, and centered 2D NIfTI export."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
import SimpleITK as sitk
import tifffile

from .io_space import array_to_centered_sitk_2d


def load_pli_raw(pli_path: Path) -> np.ndarray:
    """Load a 2D PLI image from TIFF or NIfTI without altering resolution."""
    suffixes = "".join(pli_path.suffixes).lower()
    if suffixes.endswith((".tif", ".tiff")):
        data = tifffile.imread(str(pli_path))
    elif suffixes.endswith((".nii", ".nii.gz")):
        data = np.asanyarray(nib.load(str(pli_path)).dataobj)
    else:
        raise ValueError(f"Unsupported PLI format: {pli_path}")

    if data.ndim == 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 2:
        raise ValueError(f"Expected 2D grayscale PLI image, got shape {data.shape}.")
    return data


def clean_transmittance_border_zeros(arr: np.ndarray) -> np.ndarray:
    """Replace exact-zero stitching tiles touching image boundaries with the bright background level."""
    zero_mask = arr == 0
    if not np.any(zero_mask):
        return arr

    labeled, num_features = ndimage.label(zero_mask)
    if num_features == 0:
        return arr

    border_ids = np.unique(
        np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]])
    )
    border_ids = border_ids[border_ids > 0]
    if border_ids.size == 0:
        return arr

    lut = np.zeros(num_features + 1, dtype=bool)
    lut[border_ids] = True
    bg_zero_mask = lut[labeled]

    sample = arr[::4, ::4]
    nonzero = sample[sample > 0]
    fill_val = float(np.percentile(nonzero, 99)) if nonzero.size > 0 else 255.0

    cleaned = arr.copy()
    cleaned[bg_zero_mask] = np.asarray(fill_val, dtype=arr.dtype)
    return cleaned


def normalize_pli_fullres(
    arr: np.ndarray,
    channel_name: str = "retardance",
    clean_transmittance_borders: bool = True,
    p_low: float = 0.5,
    p_high: float = 99.5,
) -> np.ndarray:
    """Normalize a high-resolution PLI array to float32 [0, 1] using strided percentile estimation."""
    working = arr
    if channel_name.lower() == "transmittance" and clean_transmittance_borders:
        working = clean_transmittance_border_zeros(arr)

    sample = working[::4, ::4]
    finite_sample = sample[np.isfinite(sample)]
    low, high = np.percentile(finite_sample, [p_low, p_high])

    out = working.astype(np.float32, copy=True)
    np.nan_to_num(out, copy=False, nan=0.0, posinf=float(high), neginf=float(low))

    if high > low:
        np.clip(out, float(low), float(high), out=out)
        out -= float(low)
        out /= float(high - low)
    else:
        out.fill(0.0)

    return out


def preprocess_pli_fullres(
    pli_path: Path,
    spacing_xy_mm: tuple[float, float],
    channel_name: str = "retardance",
    clean_transmittance_borders: bool = True,
) -> sitk.Image:
    """Load, normalize, and wrap full-resolution PLI into a centered 2D SimpleITK image."""
    raw = load_pli_raw(pli_path)
    norm = normalize_pli_fullres(
        raw,
        channel_name=channel_name,
        clean_transmittance_borders=clean_transmittance_borders,
    )
    return array_to_centered_sitk_2d(norm, spacing_xy_mm)
