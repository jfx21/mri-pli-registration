from __future__ import annotations

from typing import Any

import numpy as np


MAX_STATS_ELEMENTS = 5_000_000


def downsample_for_analysis(arr: np.ndarray, max_elements: int = MAX_STATS_ELEMENTS) -> np.ndarray:
    """Return a uniformly strided view to avoid excessive RAM usage on large PLI images."""
    if arr.size <= max_elements:
        return arr
    ndim = arr.ndim
    stride = max(1, int(np.ceil((arr.size / max_elements) ** (1.0 / ndim))))
    slices = tuple(slice(None, None, stride) for _ in range(ndim))
    return arr[slices]


def compute_intensity_stats(arr: np.ndarray) -> dict[str, Any]:
    """Compute summary intensity statistics on a memory-safe sample."""
    sample = np.asarray(downsample_for_analysis(arr), dtype=np.float64)
    nan_count = int(np.isnan(sample).sum())
    inf_count = int(np.isinf(sample).sum())
    finite = sample[np.isfinite(sample)]

    if finite.size == 0:
        return {
            "min": None,
            "p01": None,
            "p50": None,
            "p99": None,
            "max": None,
            "zero_fraction": None,
            "nan_count_in_sample": nan_count,
            "inf_count_in_sample": inf_count,
            "sampled": bool(arr.size > MAX_STATS_ELEMENTS),
        }

    p01, p50, p99 = np.percentile(finite, [1, 50, 99])
    return {
        "min": float(np.min(finite)),
        "p01": float(p01),
        "p50": float(p50),
        "p99": float(p99),
        "max": float(np.max(finite)),
        "zero_fraction": round(float(np.mean(finite == 0)), 4),
        "nan_count_in_sample": nan_count,
        "inf_count_in_sample": inf_count,
        "sampled": bool(arr.size > MAX_STATS_ELEMENTS),
    }


def assess_alignment(mri_info: dict[str, Any], pli_info: dict[str, Any]) -> dict[str, Any]:
    """Evaluate dimensionality, resolution ratio, and physical-space overlap."""
    assessment: dict[str, Any] = {
        "mri_ndim": len(mri_info["dimensions"]),
        "pli_ndim": len(pli_info["dimensions"]),
        "resolution_ratio_mri_to_pli": None,
        "physical_overlap": "Undetermined (no shared affine coordinate transform)",
        "recommended_registration_mode": None,
    }

    mri_sp = mri_info.get("spacing_mm") or []
    pli_sp = pli_info.get("spacing_mm") or []
    if len(mri_sp) >= 2 and len(pli_sp) >= 2 and min(pli_sp[:2]) > 0:
        assessment["resolution_ratio_mri_to_pli"] = [
            round(mri_sp[0] / pli_sp[0], 2),
            round(mri_sp[1] / pli_sp[1], 2),
        ]

    if assessment["mri_ndim"] == 3 and assessment["pli_ndim"] == 2:
        assessment["recommended_registration_mode"] = "2D-to-2D (after MRI slice extraction) or 2D-to-3D"
    elif assessment["mri_ndim"] == 3 and assessment["pli_ndim"] == 3:
        assessment["recommended_registration_mode"] = "3D-to-3D"
    else:
        assessment["recommended_registration_mode"] = "2D-to-2D"

    mri_bb = mri_info.get("bounding_box_mm")
    pli_bb = pli_info.get("bounding_box_mm")
    if mri_bb and pli_bb and mri_info.get("affine_present") and pli_info.get("affine_present"):
        overlaps = [
            min(mri_bb["max_mm"][ax], pli_bb["max_mm"][ax]) > max(mri_bb["min_mm"][ax], pli_bb["min_mm"][ax])
            for ax in range(3)
        ]
        if all(overlaps):
            assessment["physical_overlap"] = "YES - physical bounding boxes overlap"
        else:
            assessment["physical_overlap"] = "NO - physical bounding boxes do not overlap"

    return assessment


def print_image_summary(label: str, info: dict[str, Any]) -> None:
    """Print structured metadata and intensity statistics for a single image."""
    print(f"\n{label} ({info['format']})")
    print(f"File:        {info['path']}")
    print(f"Dimensions:  {info['dimensions']} | dtype: {info['dtype']}")
    print(f"Spacing mm:  {info['spacing_mm']}")
    if "orientation_axcodes" in info:
        print(f"Orientation: {info['orientation_axcodes']} (sform={info['sform_code']}, qform={info['qform_code']})")
    if "spacing_source" in info:
        print(f"Spacing src: {info['spacing_source']}")
    if info.get("bounding_box_mm"):
        bb = info["bounding_box_mm"]
        print(f"BBox (mm):   min={bb['min_mm']} -> max={bb['max_mm']}")
    st = info["intensity"]
    print(
        f"Intensity:   min={st['min']}, p01={st['p01']}, p50={st['p50']}, "
        f"p99={st['p99']}, max={st['max']} | zeros={st['zero_fraction']} | NaNs={st['nan_count_in_sample']}"
    )


def print_alignment_summary(alignment: dict[str, Any]) -> None:
    print("\nINITIAL ALIGNMENT ASSESSMENT")
    print(f"MRI/PLI resolution ratio:     {alignment['resolution_ratio_mri_to_pli']}")
    print(f"Physical overlap (BBox):      {alignment['physical_overlap']}")
    print(f"Recommended registration:     {alignment['recommended_registration_mode']}")
