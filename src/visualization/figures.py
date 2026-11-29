"""Task 8 figures built from the comparison panels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import SimpleITK as sitk

from src.preprocess.io_space import resolve_repo_path
from src.registration import load_syn_transform, load_transform

from .panels import DisplayPair, checkerboard, contour_rgb, overlay_rgb, structure_edges

METHOD_LABELS = {
    "identity": "Identity (no registration)",
    "rigid": "Rigid",
    "affine": "Affine",
    "bspline": "Affine + B-Spline",
    "syn": "Affine + SyN",
}
# Regions of interest in MRI physical space (x0, x1, y0, y1) in mm, y downward.
DEFAULT_ROIS = {
    "corpus callosum midline": (-11.0, 5.0, -1.0, 11.0),
    "left loop / cingulum": (-20.0, -4.0, -11.0, 1.0),
}


def load_registration_transforms(contract: dict[str, Any], repo_root: Path) -> dict[str, sitk.Transform]:
    """Identity, Rigid, Affine, B-Spline and SyN transforms (MRI point -> PLI point) from the contract paths."""
    base, defo = contract["baseline_registration"], contract["deformable_registration"]
    return {
        "identity": sitk.Transform(2, sitk.sitkIdentity),
        "rigid": load_transform(resolve_repo_path(base["rigid_transform_path"], repo_root)),
        "affine": load_transform(resolve_repo_path(base["affine_transform_path"], repo_root)),
        "bspline": load_transform(resolve_repo_path(defo["bspline_transform_path"], repo_root)),
        "syn": load_syn_transform(
            resolve_repo_path(defo["initial_transform_path"], repo_root),
            resolve_repo_path(defo["syn_warp_path"], repo_root),
        ),
    }


def _panel_images(pair: DisplayPair, tile_mm: float) -> dict[str, Any]:
    edges = structure_edges(pair.mri, within=pair.mri_mask)
    return {
        "MRI (dti_FA)": (pair.mri, "gray"),
        "PLI (registered)": (pair.pli, "gray"),
        "Overlay (red MRI, cyan PLI)": (overlay_rgb(pair.mri, pair.pli), None),
        f"Checkerboard ({tile_mm:g} mm tiles)": (checkerboard(pair.mri, pair.pli, tile_mm, pair.spacing_mm), "gray"),
        "MRI edges (red) on PLI": (contour_rgb(pair.pli, edges), None),
    }


def save_method_comparison(
    pairs: dict[str, DisplayPair],
    output_path: Path,
    tile_mm: float = 3.0,
    xlim: tuple[float, float] = (-24.0, 22.0),
    ylim: tuple[float, float] = (15.0, -11.0),
) -> Path:
    """One row per method, columns: MRI | PLI | overlay | checkerboard | MRI edges on PLI."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(pairs)
    fig, axes = plt.subplots(n_rows, 5, figsize=(22, 3.6 * n_rows), squeeze=False)
    for r, (method, pair) in enumerate(pairs.items()):
        for c, (title, (img, cmap)) in enumerate(_panel_images(pair, tile_mm).items()):
            ax = axes[r, c]
            ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0, extent=pair.extent, interpolation="nearest")
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(METHOD_LABELS.get(method, method), fontsize=11)
    fig.suptitle("Task 8: MRI vs full-resolution PLI after each registration method (MRI space, 0.1 mm display grid)",
                 fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_path, dpi=110)
    plt.close(fig)
    return output_path


def save_zoom_comparison(
    pairs: dict[str, DisplayPair],
    output_path: Path,
    rois: dict[str, tuple[float, float, float, float]] | None = None,
) -> Path:
    """For every region of interest two rows (overlay, MRI edges on PLI); one column per method."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rois = rois or DEFAULT_ROIS
    n_cols = len(pairs)
    fig, axes = plt.subplots(2 * len(rois), n_cols, figsize=(4.2 * n_cols, 3.6 * 2 * len(rois)), squeeze=False)
    for k, (roi_name, (x0, x1, y0, y1)) in enumerate(rois.items()):
        for c, (method, pair) in enumerate(pairs.items()):
            edges = structure_edges(pair.mri, within=pair.mri_mask)
            for j, (kind, img) in enumerate((("overlay", overlay_rgb(pair.mri, pair.pli)), ("MRI edges on PLI", contour_rgb(pair.pli, edges)))):
                ax = axes[2 * k + j, c]
                ax.imshow(img, extent=pair.extent, interpolation="nearest")
                ax.set_xlim(x0, x1)
                ax.set_ylim(y1, y0)
                ax.tick_params(labelsize=6)
                if k == 0 and j == 0:
                    ax.set_title(METHOD_LABELS.get(method, method), fontsize=10)
                if c == 0:
                    ax.set_ylabel(f"{roi_name}\n{kind}", fontsize=9)
    fig.suptitle("Task 8: zoomed regions (red = MRI, cyan = PLI / red = MRI edges on PLI)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=110)
    plt.close(fig)
    return output_path
