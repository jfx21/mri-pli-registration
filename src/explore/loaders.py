"""Loaders for NIfTI and TIFF medical imaging files and dataset directory discovery."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import tifffile

from .stats import compute_intensity_stats


SUPPORTED_SUFFIXES = (".nii", ".nii.gz", ".tif", ".tiff")


def list_imaging_files(root_dir: Path) -> list[Path]:
    """Recursively list supported MRI/PLI imaging files under root_dir."""
    if not root_dir.exists():
        return []
    files = [
        p
        for p in sorted(root_dir.rglob("*"))
        if p.is_file() and "".join(p.suffixes).lower().endswith(SUPPORTED_SUFFIXES)
    ]
    return files


def _nifti_bounding_box_mm(shape: tuple[int, ...], affine: np.ndarray) -> dict[str, list[float]]:
    """Compute world-space bounding box (min/max XYZ in mm) from a NIfTI affine."""
    spatial_shape = shape[:3]
    ranges = [(0, max(0, dim - 1)) for dim in spatial_shape]
    if len(ranges) == 2:
        ranges.append((0, 0))
    corners = np.array(list(itertools.product(*ranges)), dtype=np.float64)
    corners_h = np.hstack([corners, np.ones((corners.shape[0], 1))])
    world_corners = (affine @ corners_h.T).T[:, :3]
    return {
        "min_mm": [round(float(v), 4) for v in world_corners.min(axis=0)],
        "max_mm": [round(float(v), 4) for v in world_corners.max(axis=0)],
    }


def inspect_nifti(path: Path) -> tuple[dict[str, Any], np.ndarray]:
    """Load metadata and array data from a NIfTI file."""
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    zooms = [round(float(z), 6) for z in img.header.get_zooms()[: min(3, data.ndim)]]
    axcodes = "".join(nib.aff2axcodes(img.affine))
    sform_code = int(img.header["sform_code"])
    qform_code = int(img.header["qform_code"])

    info = {
        "path": str(path),
        "format": "NIfTI",
        "dimensions": [int(d) for d in data.shape],
        "dtype": str(data.dtype),
        "spacing_mm": zooms,
        "orientation_axcodes": axcodes,
        "sform_code": sform_code,
        "qform_code": qform_code,
        "affine_present": bool(sform_code > 0 or qform_code > 0),
        "bounding_box_mm": _nifti_bounding_box_mm(data.shape, img.affine),
        "intensity": compute_intensity_stats(data),
    }
    return info, data


def _extract_tiff_spacing_mm(tif: tifffile.TiffFile) -> tuple[list[float] | None, str]:
    """Attempt to read physical pixel spacing (in mm) from TIFF tags."""
    tags = tif.pages[0].tags
    if "XResolution" not in tags or "YResolution" not in tags:
        return None, "Missing XResolution/YResolution tags in TIFF header"

    def _rational_to_float(val: Any) -> float | None:
        if isinstance(val, tuple) and len(val) == 2 and val[1] != 0:
            return float(val[0]) / float(val[1])
        if isinstance(val, (int, float)) and val != 0:
            return float(val)
        return None

    x_res = _rational_to_float(tags["XResolution"].value)
    y_res = _rational_to_float(tags["YResolution"].value)
    if not x_res or not y_res:
        return None, "Invalid XResolution/YResolution tag values"

    unit_tag = tags["ResolutionUnit"].value if "ResolutionUnit" in tags else 1
    if unit_tag == 2:
        unit_mm, unit_name = 25.4, "inch"
    elif unit_tag == 3:
        unit_mm, unit_name = 10.0, "cm"
    else:
        return None, f"Unknown or missing ResolutionUnit={unit_tag} (provide manual spacing)"

    return [round(unit_mm / x_res, 6), round(unit_mm / y_res, 6)], f"Parsed from TIFF tags (unit: {unit_name})"


def inspect_tiff(path: Path, manual_spacing: list[float] | None = None) -> tuple[dict[str, Any], np.ndarray]:
    """Load metadata and array data from a TIFF file."""
    with tifffile.TiffFile(str(path)) as tif:
        detected_spacing, spacing_note = _extract_tiff_spacing_mm(tif)
        num_pages = len(tif.pages)
        axes = tif.series[0].axes if tif.series else "unknown"
        data = tif.asarray()

    if manual_spacing is not None:
        spacing_mm = [round(float(v), 6) for v in manual_spacing]
        spacing_source = "Manually specified"
    else:
        spacing_mm = detected_spacing
        spacing_source = spacing_note

    info = {
        "path": str(path),
        "format": "TIFF",
        "dimensions": [int(d) for d in data.shape],
        "dtype": str(data.dtype),
        "num_pages": num_pages,
        "axes": axes,
        "spacing_mm": spacing_mm if spacing_mm is not None else [],
        "spacing_source": spacing_source,
        "affine_present": False,
        "bounding_box_mm": None,
        "intensity": compute_intensity_stats(data),
    }
    return info, data


def inspect_image(path: Path, manual_spacing: list[float] | None = None) -> tuple[dict[str, Any], np.ndarray]:
    """Dispatch loader based on file extension."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith((".nii", ".nii.gz")):
        return inspect_nifti(path)
    if suffixes.endswith((".tif", ".tiff")):
        return inspect_tiff(path, manual_spacing=manual_spacing)
    raise ValueError(f"Unsupported format: {path}. Expected {SUPPORTED_SUFFIXES}.")
