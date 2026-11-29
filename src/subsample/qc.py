"""Quality-control visualizations for Task 3 multi-resolution PLI subsampling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk


def save_subsampling_qc_figure(
    mri_img: sitk.Image,
    pyramid_records: list[dict[str, Any]],
    output_path: Path,
    channel_name: str = "retardance",
    default_level_name: str = "low_mri_matched",
) -> Path:
    """
    Generate a 2-row QC figure:
    - Row 1: Full field-of-view comparison across all subsampling levels.
    - Row 2: Central corpus callosum crop (detail preservation) + physical identity overlay vs MRI.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_levels = len(pyramid_records)
    cols = max(n_levels, 2) + 1
    fig, axes = plt.subplots(2, cols, figsize=(4.2 * cols, 7.5))

    default_img = pyramid_records[0]["image"]
    for idx, rec in enumerate(pyramid_records):
        img: sitk.Image = rec["image"]
        if rec["name"] == default_level_name:
            default_img = img

        arr = sitk.GetArrayFromImage(img)
        h, w = arr.shape
        # Central-lower ROI covering corpus callosum and inner cingulate border
        r0, r1 = int(0.35 * h), int(0.85 * h)
        c0, c1 = int(0.25 * w), int(0.75 * w)

        axes[0, idx].imshow(arr, cmap="gray", vmin=0, vmax=1)
        axes[0, idx].set_title(
            f"{rec['name']} ({rec['scale_factor']}x)\n"
            f"size={rec['dimensions']}, sp={rec['spacing_mm'][0]:.2f} mm",
            fontsize=9,
        )
        axes[0, idx].axis("off")

        axes[1, idx].imshow(arr[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1)
        axes[1, idx].set_title(f"Zoom ROI ({rec['scale_factor']}x)", fontsize=9)
        axes[1, idx].axis("off")

    # Reference MRI panel in the last column (row 1)
    mri_arr = sitk.GetArrayFromImage(mri_img)
    axes[0, -1].imshow(mri_arr, cmap="gray", vmin=0, vmax=1)
    axes[0, -1].set_title(
        f"MRI Reference\nsize={list(mri_img.GetSize())}, sp={mri_img.GetSpacing()[0]:.2f} mm",
        fontsize=9,
    )
    axes[0, -1].axis("off")

    # Physical-space identity overlay of default subsampled PLI onto MRI grid (row 2, last col)
    pli_on_mri = sitk.Resample(
        default_img,
        mri_img,
        sitk.Transform(2, sitk.sitkIdentity),
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )
    pli_on_mri_arr = sitk.GetArrayFromImage(pli_on_mri)

    rgb = np.zeros((*mri_arr.shape, 3), dtype=np.float32)
    rgb[..., 0] = np.clip(mri_arr, 0.0, 1.0)
    rgb[..., 1] = np.clip(pli_on_mri_arr, 0.0, 1.0)
    rgb[..., 2] = np.clip(pli_on_mri_arr, 0.0, 1.0)

    axes[1, -1].imshow(rgb)
    axes[1, -1].set_title(
        f"Identity Check ({default_level_name})\nRed=MRI, Cyan=PLI",
        fontsize=9,
    )
    axes[1, -1].axis("off")

    # Hide any unused subplot slots if fewer than cols-1 levels
    for extra in range(n_levels, cols - 1):
        axes[0, extra].axis("off")
        axes[1, extra].axis("off")

    fig.suptitle(f"Task 3 PLI Subsampling Pyramid QC ({channel_name})", fontsize=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
