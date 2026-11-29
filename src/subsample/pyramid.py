"""Anti-aliased multi-resolution PLI subsampling in physical 2D space."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import SimpleITK as sitk

from src.preprocess.io_space import save_sitk_image


@dataclass(frozen=True)
class SubsampleLevelSpec:
    """Configuration for a single PLI subsampling level."""

    name: str
    scale_factor: int


DEFAULT_LEVELS: tuple[SubsampleLevelSpec, ...] = (
    SubsampleLevelSpec(name="low_mri_matched", scale_factor=100),
    SubsampleLevelSpec(name="medium", scale_factor=50),
    SubsampleLevelSpec(name="high", scale_factor=25),
)


def subsample_pli_image(
    pli_full: sitk.Image,
    scale_factor: float,
    anti_alias: bool = True,
    sigma_factor: float = 0.5,
) -> sitk.Image:
    """
    Subsample a 2D PLI image by scale_factor while preserving its physical center
    and updating pixel spacing accurately in millimeters.
    """
    if scale_factor <= 0:
        raise ValueError(f"scale_factor must be positive, got {scale_factor}.")

    orig_size = pli_full.GetSize()
    orig_spacing = pli_full.GetSpacing()
    orig_origin = pli_full.GetOrigin()
    orig_direction = pli_full.GetDirection()

    new_spacing = tuple(float(sp) * float(scale_factor) for sp in orig_spacing)
    new_size = tuple(max(1, int(round(sz / float(scale_factor)))) for sz in orig_size)

    # Preserve physical center of the image in world coordinates (mm)
    orig_center = [
        o + 0.5 * (sz - 1) * sp
        for o, sz, sp in zip(orig_origin, orig_size, orig_spacing)
    ]
    new_origin = tuple(
        c - 0.5 * (sz - 1) * sp
        for c, sz, sp in zip(orig_center, new_size, new_spacing)
    )

    working = sitk.Cast(pli_full, sitk.sitkFloat32)
    if anti_alias and scale_factor > 1.0:
        sigmas_mm = [
            sigma_factor * math.sqrt(max(0.0, new_sp**2 - orig_sp**2))
            for new_sp, orig_sp in zip(new_spacing, orig_spacing)
        ]
        working = sitk.SmoothingRecursiveGaussian(working, sigmas_mm)

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputOrigin(new_origin)
    resampler.SetOutputDirection(orig_direction)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0.0)
    resampler.SetOutputPixelType(sitk.sitkFloat32)

    return resampler.Execute(working)


def generate_subsampling_pyramid(
    pli_full: sitk.Image,
    out_dir: Path,
    subject_id: str,
    channel_name: str,
    levels: tuple[SubsampleLevelSpec, ...] = DEFAULT_LEVELS,
    anti_alias: bool = True,
) -> list[dict]:
    """Generate and save all subsampled PLI levels, returning metadata records and images."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for spec in levels:
        sub_img = subsample_pli_image(
            pli_full,
            scale_factor=spec.scale_factor,
            anti_alias=anti_alias,
        )
        filename = f"{subject_id}_pli_{channel_name}_scale_{spec.scale_factor}x.nii.gz"
        out_path = save_sitk_image(sub_img, out_dir / filename)

        records.append(
            {
                "name": spec.name,
                "scale_factor": spec.scale_factor,
                "spacing_mm": [round(float(v), 6) for v in sub_img.GetSpacing()],
                "dimensions": [int(v) for v in sub_img.GetSize()],
                "path": out_path,
                "image": sub_img,
            }
        )

    return records
