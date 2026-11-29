"""Task 4B physical-space audit of the Task 1-4A handoff artifacts.

Every check returns a flat record ``{"group", "target", "check", "value", "expected", "passed"}``
so the full audit can be displayed and saved as a single table.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk

from src.preprocess.io_space import resolve_repo_path

from .baseline import extract_affine_2d, extract_euler_2d

IDENTITY_DIRECTION_2D = (1.0, 0.0, 0.0, 1.0)


def _record(group: str, target: str, check: str, value: Any, expected: Any, passed: bool) -> dict[str, Any]:
    return {
        "group": group,
        "target": target,
        "check": check,
        "value": value,
        "expected": expected,
        "passed": bool(passed),
    }


def _round_seq(values: Any, ndigits: int = 6) -> list[float]:
    return [round(float(v), ndigits) for v in values]


def physical_center_mm(img: sitk.Image) -> tuple[float, ...]:
    """Physical coordinate (mm) of the geometric image center (assumes identity direction)."""
    return tuple(
        o + 0.5 * (sz - 1) * sp
        for o, sz, sp in zip(img.GetOrigin(), img.GetSize(), img.GetSpacing())
    )


def physical_extent_mm(img: sitk.Image) -> tuple[float, ...]:
    """Physical field of view (mm) covered by the image pixels."""
    return tuple(sz * sp for sz, sp in zip(img.GetSize(), img.GetSpacing()))


def _read_header(path: Path) -> sitk.ImageFileReader:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader


def _header_as_image(path: Path) -> sitk.Image:
    """Build an empty 2D image carrying only the header geometry (avoids loading full-res pixels)."""
    reader = _read_header(path)
    img = sitk.Image([int(s) for s in reader.GetSize()], sitk.sitkUInt8)
    img.SetSpacing(reader.GetSpacing())
    img.SetOrigin(reader.GetOrigin())
    img.SetDirection(reader.GetDirection())
    return img


# ---------------------------------------------------------------------------
# 1. Image geometry
# ---------------------------------------------------------------------------


def audit_image_geometry(
    name: str,
    path: Path,
    expected_spacing_mm: list[float] | tuple[float, ...],
    expected_size: list[int] | tuple[int, ...] | None = None,
    spacing_tol: float = 1e-6,
    center_tol_mm: float = 1e-3,
) -> list[dict[str, Any]]:
    """Check existence, dimensionality, spacing, size, identity direction and centered origin."""
    group = "image_geometry"
    if not path.exists():
        return [_record(group, name, "file_exists", str(path), "exists", False)]

    img = _header_as_image(path)
    records = [_record(group, name, "file_exists", path.name, "exists", True)]
    records.append(_record(group, name, "dimension", img.GetDimension(), 2, img.GetDimension() == 2))

    spacing = img.GetSpacing()
    records.append(
        _record(
            group, name, "spacing_mm", _round_seq(spacing), _round_seq(expected_spacing_mm),
            np.allclose(spacing, expected_spacing_mm, atol=spacing_tol, rtol=0.0),
        )
    )

    if expected_size is not None:
        size = list(img.GetSize())
        records.append(_record(group, name, "size_xy", size, list(expected_size), size == list(expected_size)))

    direction = img.GetDirection()
    records.append(
        _record(
            group, name, "direction_identity", _round_seq(direction, 3), list(IDENTITY_DIRECTION_2D),
            np.allclose(direction, IDENTITY_DIRECTION_2D, atol=1e-9),
        )
    )

    center = physical_center_mm(img)
    records.append(
        _record(
            group, name, "center_at_origin_mm", _round_seq(center), f"|c| <= {center_tol_mm}",
            max(abs(c) for c in center) <= center_tol_mm,
        )
    )
    return records


def audit_same_grid(name_a: str, path_a: Path, name_b: str, path_b: Path) -> list[dict[str, Any]]:
    """Check that two images share an identical physical grid (size, spacing, origin, direction)."""
    group = "shared_grid"
    target = f"{name_a} == {name_b}"
    if not (path_a.exists() and path_b.exists()):
        return [_record(group, target, "both_exist", False, True, False)]

    a, b = _header_as_image(path_a), _header_as_image(path_b)
    same = (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-9)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-9)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-9)
    )
    value = f"size={list(a.GetSize())} vs {list(b.GetSize())}"
    return [_record(group, target, "identical_grid", value, "identical", same)]


# ---------------------------------------------------------------------------
# 2. Cross-resolution scale consistency
# ---------------------------------------------------------------------------


def audit_scale_consistency(
    mri_path: Path,
    pli_full_path: Path,
    levels: list[dict[str, Any]],
    repo_root: Path,
    expected_mri_pli_ratio: float = 100.0,
    channel: str = "retardance",
    check_mri_ratio: bool = True,
) -> list[dict[str, Any]]:
    """Check the MRI/PLI scale ratio and that each subsampled level spans the full-res PLI field of view."""
    group = "scale_consistency"
    mri = _header_as_image(mri_path)
    full = _header_as_image(pli_full_path)

    records: list[dict[str, Any]] = []
    if check_mri_ratio:
        ratio = [m / p for m, p in zip(mri.GetSpacing(), full.GetSpacing())]
        records.append(
            _record(
                group, "mri / pli_full", "spacing_ratio", _round_seq(ratio, 4), expected_mri_pli_ratio,
                np.allclose(ratio, expected_mri_pli_ratio, rtol=1e-6),
            )
        )

    full_center = physical_center_mm(full)
    full_extent = physical_extent_mm(full)
    for level in levels:
        target = f"{channel}_{level['scale_factor']}x ({level['name']})"
        factor = float(level["scale_factor"])
        level_path = resolve_repo_path(level["path"], repo_root)
        if not level_path.exists():
            records.append(_record(group, target, "file_exists", str(level_path), "exists", False))
            continue
        lvl = _header_as_image(level_path)

        expected_spacing = [sp * factor for sp in full.GetSpacing()]
        records.append(
            _record(
                group, target, "spacing == full_spacing * factor", _round_seq(lvl.GetSpacing()),
                _round_seq(expected_spacing), np.allclose(lvl.GetSpacing(), expected_spacing, rtol=1e-6),
            )
        )

        expected_size = [max(1, int(round(sz / factor))) for sz in full.GetSize()]
        records.append(
            _record(
                group, target, "size == round(full_size / factor)", list(lvl.GetSize()), expected_size,
                list(lvl.GetSize()) == expected_size,
            )
        )

        center_shift = math.dist(physical_center_mm(lvl), full_center)
        records.append(
            _record(group, target, "center_shift_vs_full_mm", round(center_shift, 6), "<= 1e-3", center_shift <= 1e-3)
        )

        # Rounding the size can drop at most half a coarse pixel on each side.
        extent_diff = [abs(a - b) for a, b in zip(physical_extent_mm(lvl), full_extent)]
        records.append(
            _record(
                group, target, "extent_diff_vs_full_mm", _round_seq(extent_diff, 4),
                f"<= 1 px ({_round_seq(lvl.GetSpacing(), 3)})",
                all(d <= sp + 1e-9 for d, sp in zip(extent_diff, lvl.GetSpacing())),
            )
        )
    return records


# ---------------------------------------------------------------------------
# 3. Transform sanity
# ---------------------------------------------------------------------------


def decompose_linear_2d(matrix: list[float] | tuple[float, ...]) -> dict[str, float]:
    """Polar decomposition of a 2x2 matrix: determinant, rotation angle (deg), principal scales, shear proxy."""
    a = np.asarray(matrix, dtype=float).reshape(2, 2)
    u, s, vt = np.linalg.svd(a)
    rot = u @ vt
    if np.linalg.det(rot) < 0:  # reflection: report the rotation part of the proper factor
        rot = u @ np.diag([1.0, -1.0]) @ vt
    return {
        "determinant": float(np.linalg.det(a)),
        "rotation_deg": float(math.degrees(math.atan2(rot[1, 0], rot[0, 0]))),
        "scale_max": float(s.max()),
        "scale_min": float(s.min()),
        "anisotropy": float(s.max() / s.min()),
    }


def audit_transform(
    name: str,
    transform_path: Path,
    kind: str,
    in_memory: sitk.Transform | None = None,
    max_rotation_deg: float = 15.0,
    scale_range: tuple[float, float] = (0.8, 1.25),
    max_translation_mm: float = 10.0,
) -> list[dict[str, Any]]:
    """Check that a saved .tfm loads, has no reflection / 90-180 deg flip / scale mismatch, and matches memory."""
    group = "transform"
    if not transform_path.exists():
        return [_record(group, name, "file_exists", str(transform_path), "exists", False)]

    loaded = sitk.ReadTransform(str(transform_path))
    concrete = extract_euler_2d(loaded) if kind == "rigid" else extract_affine_2d(loaded)
    props = decompose_linear_2d(concrete.GetMatrix())
    translation = concrete.GetTranslation()

    records = [
        _record(group, name, "file_loads", type(concrete).__name__, kind, True),
        _record(group, name, "determinant > 0 (no reflection)", round(props["determinant"], 6), "> 0", props["determinant"] > 0),
        _record(
            group, name, "rotation_deg", round(props["rotation_deg"], 4), f"|angle| <= {max_rotation_deg}",
            abs(props["rotation_deg"]) <= max_rotation_deg,
        ),
        _record(
            group, name, "principal_scales", [round(props["scale_min"], 4), round(props["scale_max"], 4)],
            list(scale_range), scale_range[0] <= props["scale_min"] and props["scale_max"] <= scale_range[1],
        ),
        _record(
            group, name, "translation_mm", _round_seq(translation, 4), f"|t| <= {max_translation_mm}",
            math.hypot(*translation) <= max_translation_mm,
        ),
    ]
    if kind == "rigid":
        records.append(
            _record(
                group, name, "rigid_scales_unity", [round(props["scale_min"], 6), round(props["scale_max"], 6)],
                [1.0, 1.0], np.allclose([props["scale_min"], props["scale_max"]], 1.0, atol=1e-6),
            )
        )

    if in_memory is not None:
        mem = extract_euler_2d(in_memory) if kind == "rigid" else extract_affine_2d(in_memory)
        same = np.allclose(mem.GetParameters(), concrete.GetParameters(), atol=1e-9) and np.allclose(
            mem.GetFixedParameters(), concrete.GetFixedParameters(), atol=1e-9
        )
        records.append(_record(group, name, "tfm_roundtrip_matches_memory", same, True, same))
    return records


# ---------------------------------------------------------------------------
# 4. Full-resolution mapping consistency
# ---------------------------------------------------------------------------


def _intensity_centroid_mm(arr_yx: np.ndarray, reference: sitk.Image) -> np.ndarray:
    weights = np.clip(arr_yx, 0.0, None)
    total = weights.sum()
    rows, cols = np.indices(arr_yx.shape)
    origin, spacing = reference.GetOrigin(), reference.GetSpacing()
    return np.array(
        [
            origin[0] + spacing[0] * (cols * weights).sum() / total,
            origin[1] + spacing[1] * (rows * weights).sum() / total,
        ]
    )


def audit_fullres_mapping(
    fixed: sitk.Image,
    pli_sub: sitk.Image,
    pli_full: sitk.Image,
    transform: sitk.Transform,
    sigma_factor: float = 0.5,
    min_ncc: float = 0.99,
    max_centroid_shift_px: float = 0.1,
    target: str = "affine",
) -> list[dict[str, Any]]:
    """Check that the transform estimated on subsampled PLI maps full-res PLI to the same place.

    Full-res PLI is low-pass filtered with the same anti-aliasing rule as ``src/subsample/pyramid.py``
    (sigma = sigma_factor * sqrt(target_sp^2 - full_sp^2)), then both PLI images are resampled onto the
    fixed MRI grid. If both live in the same physical space, the two results must be near-identical.
    """
    group = "fullres_mapping"
    fixed_sp = fixed.GetSpacing()
    full_f = sitk.Cast(pli_full, sitk.sitkFloat32)
    sigmas = [
        sigma_factor * math.sqrt(max(0.0, fsp**2 - psp**2))
        for fsp, psp in zip(fixed_sp, pli_full.GetSpacing())
    ]
    full_smoothed = sitk.SmoothingRecursiveGaussian(full_f, sigmas)

    def _to_fixed(img: sitk.Image) -> np.ndarray:
        out = sitk.Resample(sitk.Cast(img, sitk.sitkFloat32), fixed, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        return sitk.GetArrayFromImage(out)

    sub_on_fixed = _to_fixed(pli_sub)
    full_on_fixed = _to_fixed(full_smoothed)

    ncc = float(np.corrcoef(sub_on_fixed.ravel(), full_on_fixed.ravel())[0, 1])
    shift_mm = float(
        np.linalg.norm(_intensity_centroid_mm(sub_on_fixed, fixed) - _intensity_centroid_mm(full_on_fixed, fixed))
    )
    max_shift_mm = max_centroid_shift_px * min(fixed_sp)
    return [
        _record(group, target, "ncc(subsampled, full-res) on MRI grid", round(ncc, 5), f">= {min_ncc}", ncc >= min_ncc),
        _record(
            group, target, "centroid_shift_mm", round(shift_mm, 5),
            f"<= {round(max_shift_mm, 4)} ({max_centroid_shift_px} MRI px)", shift_mm <= max_shift_mm,
        ),
    ]


# ---------------------------------------------------------------------------
# Contract-driven audit runner
# ---------------------------------------------------------------------------


def audit_contract_images(contract: dict[str, Any], repo_root: Path) -> list[dict[str, Any]]:
    """Run image-geometry, shared-grid and scale checks for every image registered in the contract."""
    pre = contract["preprocessing"]
    sub = contract["subsampling"]
    dataset = contract["dataset"]

    def p(key: str) -> Path:
        return resolve_repo_path(pre[key], repo_root)

    mri_sp = pre["mri_processed_spacing_mm"]
    pli_sp = pre["pli_fullres_spacing_mm"]
    pli_full_size = list(reversed(dataset["pli_original_dimensions"]))  # contract stores (rows, cols)

    records: list[dict[str, Any]] = []
    records += audit_image_geometry("mri_primary", p("mri_processed_path"), mri_sp)
    for key, name in [("mri_mask_processed_path", "mri_mask"), ("mri_secondary_processed_path", "mri_secondary")]:
        if pre.get(key):
            records += audit_image_geometry(name, p(key), mri_sp)
            records += audit_same_grid("mri_primary", p("mri_processed_path"), name, p(key))

    records += audit_image_geometry("pli_full_primary", p("pli_fullres_processed_path"), pli_sp, pli_full_size)
    if pre.get("pli_secondary_fullres_processed_path"):
        records += audit_image_geometry(
            "pli_full_secondary", p("pli_secondary_fullres_processed_path"), pli_sp, pli_full_size
        )
        records += audit_same_grid(
            "pli_full_primary", p("pli_fullres_processed_path"),
            "pli_full_secondary", p("pli_secondary_fullres_processed_path"),
        )

    primary_channel = dataset.get("pli_selected_channel", "primary")
    secondary_channel = sub.get("secondary_channel", "secondary")
    level_sets = [(primary_channel, sub.get("levels", []), "pli_fullres_processed_path")]
    if sub.get("secondary_levels"):
        level_sets.append((secondary_channel, sub["secondary_levels"], "pli_secondary_fullres_processed_path"))

    for i, (channel, levels, full_key) in enumerate(level_sets):
        for level in levels:
            records += audit_image_geometry(
                f"{channel}_{level['scale_factor']}x",
                resolve_repo_path(level["path"], repo_root),
                level["spacing_mm"],
                level.get("dimensions"),
            )
        records += audit_scale_consistency(
            p("mri_processed_path"), p(full_key), levels, repo_root, channel=channel, check_mri_ratio=(i == 0)
        )

    if sub.get("secondary_levels"):
        secondary_by_name = {lvl["name"]: lvl for lvl in sub["secondary_levels"]}
        for level in sub.get("levels", []):
            if level["name"] in secondary_by_name:
                records += audit_same_grid(
                    f"{primary_channel}_{level['scale_factor']}x", resolve_repo_path(level["path"], repo_root),
                    f"{secondary_channel}_{level['scale_factor']}x",
                    resolve_repo_path(secondary_by_name[level["name"]]["path"], repo_root),
                )
    return records


def audit_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert audit records into a display/CSV-friendly DataFrame."""
    df = pd.DataFrame.from_records(records, columns=["group", "target", "check", "value", "expected", "passed"])
    df["value"] = df["value"].astype(str)
    df["expected"] = df["expected"].astype(str)
    return df


def save_audit_table(df: pd.DataFrame, output_path: Path) -> Path:
    """Save the audit table as CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path
