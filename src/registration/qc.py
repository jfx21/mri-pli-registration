"""Visualization helpers for Task 4A baseline and Task 5 deformable registration QC."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk


def _make_rgb_overlay(fixed_arr: np.ndarray, moving_arr: np.ndarray) -> np.ndarray:
    """Create Red (MRI) + Cyan (PLI) composite RGB overlay."""
    rgb = np.zeros((*fixed_arr.shape, 3), dtype=np.float32)
    rgb[..., 0] = np.clip(fixed_arr, 0.0, 1.0)
    rgb[..., 1] = np.clip(moving_arr, 0.0, 1.0)
    rgb[..., 2] = np.clip(moving_arr, 0.0, 1.0)
    return rgb


def save_poc_overlay_figure(
    mri_img: sitk.Image,
    pli_identity: sitk.Image,
    pli_rigid: sitk.Image,
    pli_affine: sitk.Image,
    pli_fullres_affine: sitk.Image,
    output_path: Path,
    mri_mask: sitk.Image | None = None,
) -> Path:
    """
    Save the 4-panel POC sanity-check figure (results/figures/poc_overlay_check.png):
    1. Before registration (Identity)
    2. After Rigid (Euler2D)
    3. After Affine (subsampled PLI)
    4. After Affine applied to original full-resolution PLI (0.004 mm/px)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mri_arr = sitk.GetArrayFromImage(mri_img)
    mask_arr = sitk.GetArrayFromImage(mri_mask) if mri_mask is not None else None

    panels = [
        ("1. Before Registration\n(Identity)", sitk.GetArrayFromImage(pli_identity)),
        ("2. After Rigid\n(Euler2DTransform)", sitk.GetArrayFromImage(pli_rigid)),
        ("3. After Affine\n(Subsampled 100x PLI)", sitk.GetArrayFromImage(pli_affine)),
        ("4. Full-Res PLI Mapped\n(Affine on 0.004 mm PLI)", sitk.GetArrayFromImage(pli_fullres_affine)),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, (title, mov_arr) in zip(axes, panels):
        ax.imshow(_make_rgb_overlay(mri_arr, mov_arr))
        if mask_arr is not None:
            ax.contour(mask_arr, levels=[0.5], colors="yellow", linewidths=0.6, alpha=0.7)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(
        "Task 4A POC Overlay Check (Red = MRI dti_FA, Cyan = PLI Retardance, White = Overlap)",
        fontsize=11,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_metric_history(
    rigid_history: list[float],
    affine_history: list[float],
) -> plt.Figure:
    """Plot Mattes Mutual Information convergence curves for Rigid and Affine stages."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))

    axes[0].plot(rigid_history, color="tab:blue", linewidth=1.5)
    axes[0].set_title(f"Rigid Convergence (final MI = {rigid_history[-1]:.4f})")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Mattes MI (lower is better)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(affine_history, color="tab:green", linewidth=1.5)
    axes[1].set_title(f"Affine Convergence (final MI = {affine_history[-1]:.4f})")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Mattes MI (lower is better)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    return fig


def _normalize(arr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Scale to [0, 1] by the 99th percentile (inside mask when given) for overlays."""
    ref = arr[mask] if mask is not None and mask.any() else arr
    hi = float(np.percentile(ref, 99)) if ref.size else 1.0
    return np.clip(arr / hi, 0.0, 1.0) if hi > 0 else arr


def save_deformable_overlay_figure(
    mri_img: sitk.Image,
    warped: dict[str, sitk.Image],
    output_path: Path,
    mri_mask: sitk.Image | None = None,
) -> Path:
    """Save one Red (MRI) / Cyan (PLI) overlay panel per method; all images must share the MRI-space grid."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_arr = sitk.GetArrayFromImage(mri_mask) > 0 if mri_mask is not None else None
    mri_arr = _normalize(sitk.GetArrayFromImage(mri_img), mask_arr)

    fig, axes = plt.subplots(1, len(warped), figsize=(5.2 * len(warped), 4.6))
    for ax, (title, img) in zip(np.atleast_1d(axes), warped.items()):
        ax.imshow(_make_rgb_overlay(mri_arr, _normalize(sitk.GetArrayFromImage(img), mask_arr)))
        if mask_arr is not None:
            ax.contour(mask_arr, levels=[0.5], colors="yellow", linewidths=0.6, alpha=0.7)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Task 5 Overlay (Red = MRI dti_FA, Cyan = full-res PLI Retardance, White = Overlap)", fontsize=11)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_deformation_field_figure(
    maps: dict[str, dict[str, np.ndarray]],
    reference: sitk.Image,
    output_path: Path,
    mri_mask: sitk.Image | None = None,
    quiver_step: int = 6,
) -> Path:
    """Save residual displacement (beyond Affine) and relative Jacobian maps, one row per deformable method."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_arr = sitk.GetArrayFromImage(mri_mask) > 0 if mri_mask is not None else None
    vmax_mag = max(float(m["residual_magnitude_mm"].max()) for m in maps.values())

    fig, axes = plt.subplots(len(maps), 2, figsize=(11, 4.2 * len(maps)), squeeze=False)
    for row, (name, m) in zip(axes, maps.items()):
        mag, disp, jac = m["residual_magnitude_mm"], m["residual_displacement"], m["jacobian_relative"]
        im0 = row[0].imshow(mag, cmap="magma", vmin=0.0, vmax=vmax_mag)
        yy, xx = np.mgrid[0 : mag.shape[0] : quiver_step, 0 : mag.shape[1] : quiver_step]
        sp = reference.GetSpacing()
        row[0].quiver(xx, yy, disp[::quiver_step, ::quiver_step, 0] / sp[0], disp[::quiver_step, ::quiver_step, 1] / sp[1],
                      color="cyan", angles="xy", scale_units="xy", scale=1.0, width=0.003)
        row[0].set_title(f"{name}: residual displacement beyond Affine (mm, arrows to scale)", fontsize=9)
        fig.colorbar(im0, ax=row[0], fraction=0.035)
        im1 = row[1].imshow(jac, cmap="RdBu_r", vmin=0.5, vmax=1.5)
        row[1].set_title(f"{name}: relative Jacobian det (<1 shrink, >1 expand, <=0 fold)", fontsize=9)
        fig.colorbar(im1, ax=row[1], fraction=0.035)
        for ax in row:
            if mask_arr is not None:
                ax.contour(mask_arr, levels=[0.5], colors="lime", linewidths=0.6, alpha=0.8)
            ax.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
