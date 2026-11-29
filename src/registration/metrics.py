"""Task 5 cross-modal similarity metrics (MI, NMI, NCC) for comparing registration results.

All metrics are evaluated on the fixed MRI physical grid, inside the fixed mask, so every registration
method (Identity, Rigid, Affine, B-Spline, SyN) is scored on exactly the same pixels:

* ``mi``         - histogram mutual information ``H(A) + H(B) - H(A, B)`` in nats (higher is better)
* ``nmi``        - Studholme normalized MI ``(H(A) + H(B)) / H(A, B)`` in ``[1, 2]`` (higher is better)
* ``ncc``        - Pearson normalized cross-correlation in ``[-1, 1]`` (higher is better; assumes a linear
  intensity relation, so for FA vs Retardance it is a secondary, mono-modal style indicator)
* ``mattes_mi``  - SimpleITK Mattes MI as used by the optimizer (negative, lower is better), evaluated
  with the same binning as the registration so it can be compared with the optimizer's final value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk

from .baseline import resample_moving_to_fixed

DEFAULT_HISTOGRAM_BINS = 32
GRID_TOLERANCE = 1e-6


def _check_same_grid(a: sitk.Image, b: sitk.Image, name_a: str, name_b: str) -> None:
    """Raise if two images do not share size, spacing, origin and direction."""
    if a.GetSize() != b.GetSize():
        raise ValueError(f"{name_a} and {name_b} differ in size: {a.GetSize()} vs {b.GetSize()}.")
    for label, va, vb in (
        ("spacing", a.GetSpacing(), b.GetSpacing()),
        ("origin", a.GetOrigin(), b.GetOrigin()),
        ("direction", a.GetDirection(), b.GetDirection()),
    ):
        if not np.allclose(va, vb, rtol=0.0, atol=GRID_TOLERANCE):
            raise ValueError(f"{name_a} and {name_b} differ in {label}: {va} vs {vb}.")


def masked_samples(
    fixed: sitk.Image,
    moving_on_fixed: sitk.Image,
    fixed_mask: sitk.Image | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return paired 1D intensity samples of two images on the same grid, restricted to the mask."""
    _check_same_grid(fixed, moving_on_fixed, "fixed", "moving_on_fixed")
    a = sitk.GetArrayFromImage(fixed).astype(np.float64).ravel()
    b = sitk.GetArrayFromImage(moving_on_fixed).astype(np.float64).ravel()
    keep = np.isfinite(a) & np.isfinite(b)
    if fixed_mask is not None:
        _check_same_grid(fixed, fixed_mask, "fixed", "fixed_mask")
        keep &= sitk.GetArrayFromImage(fixed_mask).ravel() > 0
    if not keep.any():
        raise ValueError("No valid samples inside the mask.")
    return a[keep], b[keep]


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _entropies(a: np.ndarray, b: np.ndarray, bins: int) -> tuple[float, float, float]:
    """Marginal and joint Shannon entropies (nats) from a ``bins x bins`` joint histogram."""
    if bins < 2:
        raise ValueError("bins must be >= 2.")
    joint, _, _ = np.histogram2d(a, b, bins=bins)
    p_ab = joint / joint.sum()
    return _entropy(p_ab.sum(axis=1)), _entropy(p_ab.sum(axis=0)), _entropy(p_ab.ravel())


def mutual_information(a: np.ndarray, b: np.ndarray, bins: int = DEFAULT_HISTOGRAM_BINS) -> float:
    """Histogram mutual information ``H(A) + H(B) - H(A, B)`` in nats."""
    h_a, h_b, h_ab = _entropies(a, b, bins)
    return h_a + h_b - h_ab


def normalized_mutual_information(a: np.ndarray, b: np.ndarray, bins: int = DEFAULT_HISTOGRAM_BINS) -> float:
    """Studholme normalized mutual information ``(H(A) + H(B)) / H(A, B)`` in ``[1, 2]``."""
    h_a, h_b, h_ab = _entropies(a, b, bins)
    if h_ab == 0.0:
        return float("nan")
    return (h_a + h_b) / h_ab


def normalized_cross_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson normalized cross-correlation; NaN when either sample set is constant."""
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(a0 * b0) / denom)


def mattes_mutual_information(
    fixed: sitk.Image,
    moving: sitk.Image,
    transform: sitk.Transform,
    fixed_mask: sitk.Image | None = None,
    number_of_histogram_bins: int = 50,
) -> float:
    """SimpleITK Mattes MI (as minimized by the registration; lower is better) for one transform.

    ``moving`` is the original moving image (any grid); the transform maps fixed -> moving physical points.
    The transform is passed as the fixed moving-initial transform with an identity optimizable transform, so
    composites containing a ``DisplacementFieldTransform`` (ANTs SyN) are evaluated like linear transforms.
    """
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=int(number_of_histogram_bins))
    reg.SetMetricSamplingStrategy(sitk.ImageRegistrationMethod.NONE)
    reg.SetInterpolator(sitk.sitkLinear)
    if fixed_mask is not None:
        reg.SetMetricFixedMask(sitk.Cast(fixed_mask, sitk.sitkUInt8))
    reg.SetMovingInitialTransform(transform)
    reg.SetInitialTransform(sitk.TranslationTransform(fixed.GetDimension()), inPlace=False)
    return float(reg.MetricEvaluate(sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving, sitk.sitkFloat32)))


def evaluate_alignment(
    fixed: sitk.Image,
    moving_on_fixed: sitk.Image,
    fixed_mask: sitk.Image | None = None,
    bins: int = DEFAULT_HISTOGRAM_BINS,
) -> dict[str, float]:
    """Compute MI, NMI and NCC between the fixed image and a moving image already resampled onto it."""
    a, b = masked_samples(fixed, moving_on_fixed, fixed_mask)
    return {
        "n_pixels": int(a.size),
        "mi": mutual_information(a, b, bins),
        "nmi": normalized_mutual_information(a, b, bins),
        "ncc": normalized_cross_correlation(a, b),
    }


def compare_alignments(
    fixed: sitk.Image,
    moving: sitk.Image,
    transforms: dict[str, sitk.Transform],
    fixed_mask: sitk.Image | None = None,
    bins: int = DEFAULT_HISTOGRAM_BINS,
    mattes_bins: int = 50,
) -> pd.DataFrame:
    """Score several transforms of the same moving image on the fixed grid; one row per transform."""
    rows: list[dict[str, Any]] = []
    for name, transform in transforms.items():
        warped = resample_moving_to_fixed(moving, fixed, transform)
        row: dict[str, Any] = {"method": name}
        row.update(evaluate_alignment(fixed, warped, fixed_mask, bins))
        row["mattes_mi"] = mattes_mutual_information(fixed, moving, transform, fixed_mask, mattes_bins)
        rows.append(row)
    return pd.DataFrame(rows, columns=["method", "n_pixels", "mi", "nmi", "ncc", "mattes_mi"])
