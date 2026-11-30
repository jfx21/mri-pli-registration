"""Task 8 failure case analysis figures.

* landmark errors: every landmark at its true scale, annotated PLI position vs where each method maps the MRI landmark
* start-pose failures: Task 7 wrong starts that do not recover, re-registered deterministically and shown as overlays
* SyN texture fitting: relative Jacobian and overlay where SyN deforms most, next to B-Spline
* default vs candidate configuration (Task 7 recommendation) on the same start
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk

from .figures import CONTOUR_STYLE, METHOD_LABELS
from .panels import DisplayPair, image_extent, normalize, overlay_rgb

ANNOTATED_COLOR = "#ffd400"


def save_landmark_error_figure(
    pli: sitk.Image,
    tre_table: pd.DataFrame,
    output_path: Path,
    methods: tuple[str, ...] = ("affine", "bspline", "syn"),
    half_width_mm: float = 2.5,
    reliability: str | None = "point",
) -> Path:
    """Grid landmark x method: PLI window (centered on the error vector, wide enough to contain it) with the annotated
    PLI landmark, the mapped MRI landmark and the error vector.

    ``tre_table`` is ``compare_tre`` output with columns ``method, landmark_id, reliability, mapped_x_mm,
    mapped_y_mm, error_x_mm, error_y_mm, tre_mm`` (annotated PLI position = mapped - error).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if reliability is not None:  # by default only the well-defined landmarks (edge landmarks are ambiguous)
        tre_table = tre_table[tre_table["reliability"] == reliability]
    landmarks = list(dict.fromkeys(tre_table["landmark_id"]))
    arr = normalize(sitk.GetArrayFromImage(pli).astype(np.float32))
    extent = image_extent(pli)
    fig, axes = plt.subplots(len(landmarks), len(methods), figsize=(4.6 * len(methods), 4.3 * len(landmarks)), squeeze=False)
    for r, lid in enumerate(landmarks):
        for c, method in enumerate(methods):
            row = tre_table[(tre_table["landmark_id"] == lid) & (tre_table["method"] == method)].iloc[0]
            mx, my = float(row["mapped_x_mm"]), float(row["mapped_y_mm"])
            px, py = mx - float(row["error_x_mm"]), my - float(row["error_y_mm"])
            ax = axes[r, c]
            ax.imshow(arr, cmap="gray", vmin=0, vmax=1, extent=extent)
            ax.annotate("", xy=(px, py), xytext=(mx, my), arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.2})
            st = CONTOUR_STYLE[method]
            ax.scatter([mx], [my], s=60, marker="o", facecolors="none", edgecolors=st["color"], linewidths=2, zorder=4)
            ax.scatter([px], [py], s=70, marker="x", color=ANNOTATED_COLOR, linewidths=2, zorder=5)
            half = max(half_width_mm, float(row["tre_mm"]) * 0.6 + 0.5)  # keep the whole error vector in view
            cx, cy = 0.5 * (px + mx), 0.5 * (py + my)
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy + half, cy - half)
            ax.tick_params(labelsize=8)
            ax.set_title(f"{METHOD_LABELS.get(method, method)}: TRE {row['tre_mm']:.2f} mm", fontsize=12)
            if c == 0:
                ax.set_ylabel(lid, fontsize=12)
    fig.suptitle("Landmark errors on PLI\nyellow x = annotated PLI landmark, circle = MRI landmark mapped by the method, "
                 "arrow = error", fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    return output_path


def save_case_overlays(
    cases: dict[str, DisplayPair],
    captions: dict[str, str],
    output_path: Path,
    title: str,
    xlim: tuple[float, float] = (-24.0, 22.0),
    ylim: tuple[float, float] = (15.0, -11.0),
    n_cols: int = 3,
) -> Path:
    """One overlay panel (red = MRI, cyan = PLI) per case, with a caption under each panel."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = int(np.ceil(len(cases) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.0 * n_cols, 5.2 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, pair) in zip(axes.ravel(), cases.items()):
        ax.axis("on")
        ax.imshow(overlay_rgb(pair.mri, pair.pli), extent=pair.extent)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.tick_params(labelsize=8)
        ax.set_title(name, fontsize=13)
        ax.set_xlabel(captions.get(name, ""), fontsize=11)
    fig.suptitle(title, fontsize=15)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    return output_path


def save_syn_texture_figure(
    pairs: dict[str, DisplayPair],
    jacobians: dict[str, np.ndarray],
    jacobian_extent: list[float],
    roi: tuple[float, float, float, float],
    output_path: Path,
) -> Path:
    """Rows B-Spline / SyN: overlay and relative Jacobian (diverging, 1 = no area change) zoomed on ``roi``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x0, x1, y0, y1 = roi
    fig, axes = plt.subplots(len(pairs), 2, figsize=(12, 4.6 * len(pairs)), squeeze=False)
    for r, (method, pair) in enumerate(pairs.items()):
        axes[r, 0].imshow(overlay_rgb(pair.mri, pair.pli), extent=pair.extent)
        im = axes[r, 1].imshow(jacobians[method], cmap="RdBu_r", vmin=0.4, vmax=1.6, extent=jacobian_extent)
        fig.colorbar(im, ax=axes[r, 1], fraction=0.04, label="relative Jacobian (<1 shrink, >1 expand)")
        for c, kind in enumerate(("overlay (red MRI, cyan PLI)", "non-linear area change")):
            ax = axes[r, c]
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            ax.tick_params(labelsize=7)
            ax.set_title(f"{METHOD_LABELS.get(method, method)}: {kind}", fontsize=10)
    fig.suptitle("Where the deformable methods deform most (MRI space)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    return output_path
