"""Task 6 validation figures: landmark placement, TRE per method, and segmentation overlap contours."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk

# Categorical slots 1-2 of the dataviz reference palette (validated: CVD dE 26.6, normal dE 35.2 on white);
# slot 2 is below 3:1 contrast on white, so every bar carries a direct value label and the notebook shows the table.
RATER_COLORS = {"claude": "#257de0", "contributor2": "#f47230"}
RATER_LABELS = {"claude": "Claude (primary rater)", "contributor2": "Contributor 2 (second rater)"}
TEXT_SECONDARY = "#5c5c5c"
GRID_COLOR = "#e6e6e6"


def _extent(img: sitk.Image) -> list[float]:
    (ox, oy), (sx, sy), (nx, ny) = img.GetOrigin(), img.GetSpacing(), img.GetSize()
    return [ox - sx / 2, ox + (nx - 0.5) * sx, oy + (ny - 0.5) * sy, oy - sy / 2]


def _show(ax, img: sitk.Image, title: str) -> None:
    arr = sitk.GetArrayFromImage(img)
    vmax = float(np.percentile(arr[arr > 0], 99.5)) if (arr > 0).any() else 1.0
    ax.imshow(arr, cmap="gray", vmin=0.0, vmax=vmax, extent=_extent(img))
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("x [mm]", fontsize=8)


def save_landmark_figure(
    mri: sitk.Image,
    pli: sitk.Image,
    landmarks_mri: pd.DataFrame,
    landmarks_pli: pd.DataFrame,
    output_path: Path,
) -> Path:
    """MRI and unregistered PLI with every rater's landmarks (marker shape and color per rater, ID labels)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markers = {"claude": "x", "contributor2": "+"}
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, img, df, title in (
        (axes[0], mri, landmarks_mri, "MRI (dti_FA) - landmarks"),
        (axes[1], pli, landmarks_pli, "PLI (Retardance, unregistered) - landmarks"),
    ):
        _show(ax, img, title)
        for rater, group in df.groupby("rater"):
            ax.scatter(group["x_mm"], group["y_mm"], marker=markers.get(rater, "o"), s=90, linewidths=2,
                       color=RATER_COLORS.get(rater, "white"), label=RATER_LABELS.get(rater, rater), zorder=3)
        primary = df[df["rater"] == "claude"]
        for r in primary.itertuples():
            ax.annotate(r.landmark_id[:3], (r.x_mm, r.y_mm), xytext=(6, -8), textcoords="offset points",
                        fontsize=8, color="white", weight="bold")
        ax.legend(loc="lower left", fontsize=8, framealpha=0.85)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_tre_figure(
    tre_summary: pd.DataFrame,
    inter_rater_mm: float,
    output_path: Path,
    column: str = "tre_mean_point_mm",
) -> Path:
    """Grouped bars: mean TRE per method and rater, with the inter-rater landmark distance as a reference line.

    ``tre_summary`` needs columns ``method``, ``rater`` and ``column``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(tre_summary["method"]))
    raters = list(dict.fromkeys(tre_summary["rater"]))
    width = 0.36
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k, rater in enumerate(raters):
        values = [float(tre_summary[(tre_summary["method"] == m) & (tre_summary["rater"] == rater)][column].iloc[0]) for m in methods]
        offset = (k - (len(raters) - 1) / 2) * (width + 0.02)
        bars = ax.bar(x + offset, values, width, color=RATER_COLORS.get(rater), label=RATER_LABELS.get(rater, rater),
                      edgecolor="white", linewidth=1.0, zorder=2)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#1f1f1f")
    ax.axhline(inter_rater_mm, color=TEXT_SECONDARY, linestyle="--", linewidth=1.2, zorder=3,
               label=f"Inter-rater landmark distance (PLI): {inter_rater_mm:.2f} mm")
    ax.set_xticks(x, methods)
    ax.set_ylabel("Mean TRE, well-defined landmarks [mm]")
    ax.set_title("Target registration error per method (lower is better)", fontsize=11)
    ax.grid(axis="y", color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_overlap_figure(
    mri_on_grid: sitk.Image,
    fixed_seg: np.ndarray,
    mapped_segs: dict[str, np.ndarray],
    regions: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """One panel per method: MRI segmentation (red), mapped PLI segmentation (cyan), compared region (gray)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    e = _extent(mri_on_grid)
    shape = fixed_seg.shape
    xs, ys = np.linspace(e[0], e[1], shape[1]), np.linspace(e[3], e[2], shape[0])
    fig, axes = plt.subplots(1, len(mapped_segs), figsize=(5.4 * len(mapped_segs), 4.6), squeeze=False)
    for ax, (name, seg) in zip(axes[0], mapped_segs.items()):
        _show(ax, mri_on_grid, name)
        ax.contour(xs, ys, regions[name].astype(float), levels=[0.5], colors="lightgray", linewidths=0.8)
        ax.contour(xs, ys, fixed_seg.astype(float), levels=[0.5], colors="red", linewidths=1.2)
        ax.contour(xs, ys, seg.astype(float), levels=[0.5], colors="cyan", linewidths=1.2)
    fig.suptitle("Corpus callosum / white-matter band: MRI segmentation (red) vs mapped PLI segmentation (cyan); "
                 "gray = compared region", fontsize=10)
    plt.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
