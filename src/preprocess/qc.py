"""Quality-control visualization verifying physical-space alignment after preprocessing."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk


def save_preprocessing_qc_figure(
    mri_img: sitk.Image,
    pli_img: sitk.Image,
    output_path: Path,
    mri_mask: sitk.Image | None = None,
    mri_label: str = "MRI (primary)",
    pli_label: str = "PLI (full-res)",
) -> Path:
    """
    Generate a 3-panel QC figure:
    1. Preprocessed MRI (+ mask contour if provided).
    2. Preprocessed full-res PLI (strided preview).
    3. Physical-space identity overlay (PLI resampled onto MRI grid via identity transform).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mri_arr = sitk.GetArrayFromImage(mri_img)

    pli_size = pli_img.GetSize()
    step = max(1, int(np.ceil(max(pli_size) / 1024)))
    pli_preview = sitk.GetArrayFromImage(pli_img)[::step, ::step]

    pli_on_mri = sitk.Resample(
        pli_img,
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

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].imshow(mri_arr, cmap="gray", vmin=0, vmax=1)
    if mri_mask is not None:
        axes[0].contour(sitk.GetArrayFromImage(mri_mask), levels=[0.5], colors="lime", linewidths=0.8)
    axes[0].set_title(f"{mri_label}\nsize={mri_img.GetSize()}, sp={mri_img.GetSpacing()} mm", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(pli_preview, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"{pli_label}\nsize={pli_size}, sp={pli_img.GetSpacing()} mm", fontsize=9)
    axes[1].axis("off")

    axes[2].imshow(rgb)
    axes[2].set_title("Physical-Space Identity Check\n(Red=MRI, Cyan=PLI before registration)", fontsize=9)
    axes[2].axis("off")

    fig.suptitle("Task 2 Preprocessing QC (Centered 2D Physical Coordinate Frame)", fontsize=11)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
