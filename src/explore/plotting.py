from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .stats import downsample_for_analysis


def extract_2d_preview(data: np.ndarray, max_size: int = 1024) -> np.ndarray:
    """Extract a central 2D plane and stride-downsample if larger than max_size."""
    arr = data
    while arr.ndim > 2:
        if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] > 16 and arr.shape[1] > 16:
            break
        arr = arr[..., arr.shape[-1] // 2]

    max_dim = max(arr.shape[0], arr.shape[1])
    if max_dim > max_size:
        step = int(np.ceil(max_dim / max_size))
        arr = arr[::step, ::step] if arr.ndim == 2 else arr[::step, ::step, :]
    return np.asarray(arr)


def _robust_limits(arr: np.ndarray) -> tuple[float | None, float | None]:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None, None
    vmin, vmax = np.percentile(finite, [1, 99])
    return float(vmin), float(vmax)


def plot_mri_orthogonal(
    mri_data: np.ndarray,
    title: str = "MRI Orthogonal Mid-Slices",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot mid-slices along X, Y, and Z axes for a 3D/4D MRI volume."""
    vol = mri_data[..., 0] if mri_data.ndim == 4 else mri_data
    if vol.ndim == 2:
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        vmin, vmax = _robust_limits(vol)
        ax.imshow(vol, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
    else:
        vmin, vmax = _robust_limits(downsample_for_analysis(vol))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        planes = [
            (vol[vol.shape[0] // 2, :, :], f"Axis 0 (idx={vol.shape[0] // 2})"),
            (vol[:, vol.shape[1] // 2, :], f"Axis 1 (idx={vol.shape[1] // 2})"),
            (vol[:, :, vol.shape[2] // 2], f"Axis 2 (idx={vol.shape[2] // 2})"),
        ]
        for ax, (sl, subtitle) in zip(axes, planes):
            ax.imshow(np.rot90(sl), cmap="gray", vmin=vmin, vmax=vmax)
            ax.set_title(subtitle, fontsize=10)
            ax.axis("off")
        fig.suptitle(title, fontsize=12)

    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def plot_mri_slice_grid(
    mri_data: np.ndarray,
    axis: int = 2,
    num_slices: int = 9,
    title: str | None = None,
) -> plt.Figure:
    """Plot evenly spaced slices along a selected axis to locate the target anatomical plane."""
    vol = mri_data[..., 0] if mri_data.ndim == 4 else mri_data
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume for slice grid, got shape {vol.shape}.")

    n_total = vol.shape[axis]
    indices = np.linspace(int(0.1 * n_total), int(0.9 * (n_total - 1)), num_slices, dtype=int)
    cols = int(np.ceil(np.sqrt(num_slices)))
    rows = int(np.ceil(num_slices / cols))
    vmin, vmax = _robust_limits(downsample_for_analysis(vol))

    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes_flat, indices):
        sl = np.take(vol, idx, axis=axis)
        ax.imshow(np.rot90(sl), cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"axis {axis} | slice {idx}", fontsize=9)
        ax.axis("off")

    for ax in axes_flat[len(indices) :]:
        ax.axis("off")

    fig.suptitle(title or f"MRI Slice Montage (axis={axis})", fontsize=12)
    plt.tight_layout()
    return fig


def plot_intensity_histogram(
    data: np.ndarray,
    title: str = "Intensity Distribution",
    exclude_zeros: bool = True,
) -> plt.Figure:
    """Plot a histogram of finite intensities on a memory-safe sample."""
    sample = np.asarray(downsample_for_analysis(data), dtype=np.float64)
    sample = sample[np.isfinite(sample)]
    if exclude_zeros:
        sample = sample[sample != 0]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    if sample.size > 0:
        p01, p99 = np.percentile(sample, [0.5, 99.5])
        clipped = sample[(sample >= p01) & (sample <= p99)]
        ax.hist(clipped, bins=60, color="steelblue", edgecolor="none")
    ax.set_title(f"{title} ({'non-zero' if exclude_zeros else 'all'})", fontsize=10)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Voxel / Pixel Count")
    plt.tight_layout()
    return fig


def plot_overview(
    mri_data: np.ndarray,
    pli_data: np.ndarray,
    mri_info: dict[str, Any],
    pli_info: dict[str, Any],
    save_path: Path | None = None,
) -> plt.Figure:
    """Render side-by-side overview of MRI and PLI data."""
    pli_2d = extract_2d_preview(pli_data)

    if mri_data.ndim >= 3:
        mri_vol = mri_data[..., 0] if mri_data.ndim == 4 else mri_data
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        slices = [
            (mri_vol[mri_vol.shape[0] // 2, :, :], "MRI Axis 0 mid"),
            (mri_vol[:, mri_vol.shape[1] // 2, :], "MRI Axis 1 mid"),
            (mri_vol[:, :, mri_vol.shape[2] // 2], "MRI Axis 2 mid"),
        ]
        for ax, (sl, subtitle) in zip(axes[:3], slices):
            ax.imshow(np.rot90(sl), cmap="gray")
            ax.set_title(subtitle, fontsize=10)
            ax.axis("off")
        pli_ax = axes[3]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(extract_2d_preview(mri_data), cmap="gray")
        axes[0].set_title(f"MRI {mri_info['dimensions']}", fontsize=10)
        axes[0].axis("off")
        pli_ax = axes[1]

    if pli_2d.ndim == 2:
        vmin, vmax = _robust_limits(pli_2d)
        pli_ax.imshow(pli_2d, cmap="gray", vmin=vmin, vmax=vmax)
    else:
        pli_ax.imshow(pli_2d)
    pli_ax.set_title(f"PLI {pli_info['dimensions']}", fontsize=10)
    pli_ax.axis("off")

    fig.suptitle(
        f"Dataset Exploration | MRI spacing: {mri_info['spacing_mm']} mm | PLI spacing: {pli_info['spacing_mm']} mm",
        fontsize=11,
    )
    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig
