"""Task 6 overlap metrics (Dice, HD95, ASSD) between independently segmented MRI and PLI structures.

The corpus callosum / dense white-matter band is bright in both modalities (high FA, high retardance). It is
segmented separately in each *native* image (smoothing + Otsu threshold + opening + largest component + hole fill),
the PLI segmentation is mapped into MRI space with each registration transform, and both are compared on a fine grid
covering the MRI field of view. Only the region where both images have data is compared (MRI tissue mask intersected
with the mapped PLI field of view); surface points closer than ``edge_margin_mm`` to that region's border are ignored
so that image crops do not count as segmentation boundaries.

* Dice  - ``2 |A & B| / (|A| + |B|)`` (higher is better)
* HD95  - 95th percentile of all symmetric surface-to-surface distances (mm, lower is better)
* ASSD  - average symmetric surface distance: mean of the two directed mean surface distances (mm, lower is better)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu


def segment_bright_structure(
    img: sitk.Image,
    roi: sitk.Image | None = None,
    smoothing_mm: float = 0.4,
    opening_mm: float = 0.4,
) -> tuple[sitk.Image, float]:
    """Segment the largest bright structure (Otsu inside ``roi``, or inside nonzero pixels when None).

    Returns ``(mask, threshold)``; the mask is UInt8 on the image's own grid.
    """
    spacing = float(img.GetSpacing()[0])
    arr = sitk.GetArrayFromImage(img).astype(np.float64)
    roi_arr = sitk.GetArrayFromImage(roi) > 0 if roi is not None else arr > 0
    smoothed = ndi.gaussian_filter(arr, smoothing_mm / spacing)
    threshold = float(threshold_otsu(smoothed[roi_arr]))
    seg = (smoothed > threshold) & roi_arr
    seg = ndi.binary_opening(seg, iterations=max(1, int(round(opening_mm / spacing))))
    labels, n = ndi.label(seg)
    if n == 0:
        raise ValueError("Segmentation is empty.")
    sizes = ndi.sum(seg, labels, range(1, n + 1))
    seg = ndi.binary_fill_holes(labels == 1 + int(np.argmax(sizes)))
    out = sitk.GetImageFromArray(seg.astype(np.uint8))
    out.CopyInformation(img)
    return out, threshold


def map_mask(mask: sitk.Image, reference: sitk.Image, transform: sitk.Transform) -> sitk.Image:
    """Map a binary mask onto ``reference`` (linear interpolation of the 0/1 image, threshold 0.5)."""
    warped = sitk.Resample(sitk.Cast(mask, sitk.sitkFloat32), reference, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return sitk.Cast(warped >= 0.5, sitk.sitkUInt8)


def field_of_view_mask(moving: sitk.Image, reference: sitk.Image, transform: sitk.Transform) -> sitk.Image:
    """Pixels of ``reference`` whose mapped position falls inside the moving image's field of view."""
    ones = sitk.Image(moving.GetSize(), sitk.sitkUInt8) + 1
    ones.CopyInformation(moving)
    return sitk.Cast(
        sitk.Resample(ones, reference, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8), sitk.sitkUInt8
    )


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice coefficient of two boolean arrays (NaN when both are empty)."""
    total = int(a.sum()) + int(b.sum())
    return float(2.0 * np.logical_and(a, b).sum() / total) if total else float("nan")


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndi.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)


def surface_distances(
    a: np.ndarray,
    b: np.ndarray,
    spacing_mm: tuple[float, float],
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Directed surface distances (mm) A->B and B->A; only surface points where ``valid`` is True are used."""
    sampling = (spacing_mm[1], spacing_mm[0])  # numpy order [y, x]
    surf_a, surf_b = _surface(a), _surface(b)
    if not surf_a.any() or not surf_b.any():
        raise ValueError("Both masks need a non-empty surface.")
    dist_to_b = ndi.distance_transform_edt(~surf_b, sampling=sampling)
    dist_to_a = ndi.distance_transform_edt(~surf_a, sampling=sampling)
    keep_a = surf_a if valid is None else surf_a & valid
    keep_b = surf_b if valid is None else surf_b & valid
    return dist_to_b[keep_a], dist_to_a[keep_b]


def overlap_metrics(
    fixed_mask: np.ndarray,
    moving_mask: np.ndarray,
    spacing_mm: tuple[float, float],
    region: np.ndarray,
    edge_margin_mm: float = 0.5,
) -> dict[str, float]:
    """Dice / HD95 / ASSD of two boolean masks restricted to ``region`` (same grid).

    If either mask has no surface inside the region (e.g. a failed registration), HD95 / ASSD are NaN and Dice is
    computed as usual (0 when the masks do not overlap).
    """
    a, b = fixed_mask & region, moving_mask & region
    margin_px = max(1, int(round(edge_margin_mm / min(spacing_mm))))
    valid = ndi.binary_erosion(region, iterations=margin_px, border_value=0)
    pixel_area = spacing_mm[0] * spacing_mm[1]
    hd95, assd = float("nan"), float("nan")
    if _surface(a).any() and _surface(b).any():  # a failed registration can map one mask out of the region
        d_ab, d_ba = surface_distances(a, b, spacing_mm, valid)
        if d_ab.size and d_ba.size:
            hd95 = float(np.percentile(np.concatenate([d_ab, d_ba]), 95))
            assd = float(0.5 * (d_ab.mean() + d_ba.mean()))
    return {
        "dice": dice(a, b) if (a.any() or b.any()) else float("nan"),
        "hd95_mm": hd95,
        "assd_mm": assd,
        "area_mri_mm2": float(a.sum() * pixel_area),
        "area_pli_mm2": float(b.sum() * pixel_area),
        "region_area_mm2": float(region.sum() * pixel_area),
    }


def compare_overlap(
    fixed_seg: sitk.Image,
    fixed_roi: sitk.Image,
    moving_seg: sitk.Image,
    moving: sitk.Image,
    transforms: dict[str, sitk.Transform],
    grid: sitk.Image,
    edge_margin_mm: float = 0.5,
) -> pd.DataFrame:
    """Overlap metrics of the mapped moving segmentation vs the fixed segmentation, one row per transform.

    ``grid`` is the comparison grid in fixed space (e.g. ``fixed_space_grid(mri, 0.1)``); ``fixed_seg`` and
    ``fixed_roi`` (MRI tissue mask) are brought onto it with the identity transform.
    """
    identity = sitk.Transform(grid.GetDimension(), sitk.sitkIdentity)
    fixed_arr = sitk.GetArrayFromImage(map_mask(fixed_seg, grid, identity)) > 0
    roi_arr = sitk.GetArrayFromImage(map_mask(fixed_roi, grid, identity)) > 0
    spacing = tuple(grid.GetSpacing())
    rows: list[dict[str, Any]] = []
    for name, tx in transforms.items():
        moving_arr = sitk.GetArrayFromImage(map_mask(moving_seg, grid, tx)) > 0
        region = roi_arr & (sitk.GetArrayFromImage(field_of_view_mask(moving, grid, tx)) > 0)
        rows.append({"method": name, **overlap_metrics(fixed_arr, moving_arr, spacing, region, edge_margin_mm)})
    return pd.DataFrame(rows)
