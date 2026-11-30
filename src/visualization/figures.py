"""Task 8 figures built from the comparison panels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage import measure

from src.preprocess.io_space import resolve_repo_path
from src.registration import fixed_space_grid, load_syn_transform, load_transform

from .panels import DisplayPair, checkerboard, contour_rgb, image_extent, normalize, overlay_rgb, structure_edges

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


PANEL_KINDS = {
    "overlay": "Overlay: red = MRI, cyan = PLI, white = both",
    "checkerboard": "Checkerboard: alternating MRI / PLI tiles (structures should continue across tile borders)",
    "edges": "MRI edges (red) drawn on the registered PLI",
}


def _render(pair: DisplayPair, kind: str, tile_mm: float, reference: bool = False) -> tuple[np.ndarray, str | None]:
    """Image for one panel; ``reference`` renders the MRI-only panel of the same kind."""
    if kind == "overlay":
        return (pair.mri, "gray") if reference else (overlay_rgb(pair.mri, pair.pli), None)
    if kind == "checkerboard":
        return (pair.mri, "gray") if reference else (checkerboard(pair.mri, pair.pli, tile_mm, pair.spacing_mm), "gray")
    if kind == "edges":
        edges = structure_edges(pair.mri, within=pair.mri_mask)
        return contour_rgb(pair.mri if reference else pair.pli, edges), None
    raise ValueError(f"kind must be one of {sorted(PANEL_KINDS)}.")


def save_method_panels(
    pairs: dict[str, DisplayPair],
    kind: str,
    output_path: Path,
    tile_mm: float = 3.0,
    xlim: tuple[float, float] = (-24.0, 22.0),
    ylim: tuple[float, float] = (15.0, -11.0),
    n_cols: int = 3,
) -> Path:
    """One comparison type for all methods: an MRI reference panel followed by one large panel per method."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    first = next(iter(pairs.values()))
    panels = [("MRI dti_FA (reference)", _render(first, kind, tile_mm, reference=True))]
    panels += [(METHOD_LABELS.get(m, m), _render(p, kind, tile_mm)) for m, p in pairs.items()]
    n_rows = int(np.ceil(len(panels) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.4 * n_cols, 4.6 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, (img, cmap)) in zip(axes.ravel(), panels):
        ax.axis("on")
        ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0, extent=first.extent, interpolation="nearest")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=14)
        ax.tick_params(labelsize=9)
        ax.set_xlabel("x [mm]", fontsize=10)
    fig.suptitle(PANEL_KINDS[kind], fontsize=15)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=100)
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
    fig, axes = plt.subplots(2 * len(rois), n_cols, figsize=(5.6 * n_cols, 4.4 * 2 * len(rois)), squeeze=False)
    for k, (roi_name, (x0, x1, y0, y1)) in enumerate(rois.items()):
        for c, (method, pair) in enumerate(pairs.items()):
            for j, kind in enumerate(("overlay", "edges")):
                img, cmap = _render(pair, kind, 3.0)
                ax = axes[2 * k + j, c]
                ax.imshow(img, cmap=cmap, extent=pair.extent, interpolation="nearest")
                ax.set_xlim(x0, x1)
                ax.set_ylim(y1, y0)
                ax.tick_params(labelsize=9)
                if k == 0 and j == 0:
                    ax.set_title(METHOD_LABELS.get(method, method), fontsize=14)
                if c == 0:
                    label = "overlay" if kind == "overlay" else "MRI edges on PLI"
                    ax.set_ylabel(f"{roi_name}\n{label}", fontsize=12)
    fig.suptitle("Zoomed regions (overlay: red = MRI, cyan = PLI; edges: red = MRI edges on PLI)", fontsize=15)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Full-resolution PLI view: MRI contours mapped point by point into native PLI space
# ---------------------------------------------------------------------------
# Categorical slots 1-3 of the dataviz reference palette (validated); series also differ by line style.
CONTOUR_STYLE = {
    "affine": {"color": "#257de0", "linestyle": "-", "label": "Affine"},
    "bspline": {"color": "#f47230", "linestyle": "--", "label": "Affine + B-Spline"},
    "syn": {"color": "#00b894", "linestyle": ":", "label": "Affine + SyN"},
}


def mri_isocontours_mm(
    mri: sitk.Image,
    mri_mask: sitk.Image | None = None,
    level: float = 0.5,
    spacing_mm: float = 0.1,
    smoothing_mm: float = 0.4,
    min_length_mm: float = 3.0,
) -> list[np.ndarray]:
    """Iso-contours of the smoothed, normalized MRI (``level`` of its 99th percentile) as ``(N, 2)`` arrays of MRI
    physical ``(x, y)`` points in mm; contours shorter than ``min_length_mm`` and parts outside the mask are dropped.
    """
    grid = fixed_space_grid(mri, spacing_mm)
    identity = sitk.Transform(2, sitk.sitkIdentity)
    arr = sitk.GetArrayFromImage(sitk.Resample(sitk.Cast(mri, sitk.sitkFloat32), grid, identity, sitk.sitkLinear, 0.0))
    mask_arr = None
    if mri_mask is not None:
        mask_arr = sitk.GetArrayFromImage(sitk.Resample(mri_mask, grid, identity, sitk.sitkNearestNeighbor, 0)) > 0
    norm = normalize(ndi.gaussian_filter(arr, smoothing_mm / spacing_mm), mask_arr)
    if mask_arr is not None:
        norm = np.where(ndi.binary_erosion(mask_arr, iterations=4), norm, np.nan)
    (ox, oy), (sx, sy) = grid.GetOrigin(), grid.GetSpacing()
    out = []
    for c in measure.find_contours(norm, level):
        xy = np.column_stack([ox + c[:, 1] * sx, oy + c[:, 0] * sy])
        if np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)) >= min_length_mm:
            out.append(xy)
    return out


DEFAULT_CONTOUR_LEVELS = (0.25, 0.5)  # 0.25 outlines the dark loops / spots, 0.5 the bright corpus callosum


def mri_contour_set(mri: sitk.Image, mri_mask: sitk.Image | None = None, levels: tuple[float, ...] = DEFAULT_CONTOUR_LEVELS) -> list[np.ndarray]:
    """MRI iso-contours at several normalized intensity levels (see ``mri_isocontours_mm``)."""
    return [line for level in levels for line in mri_isocontours_mm(mri, mri_mask, level=level)]


def map_points(points_mm: np.ndarray, transform: sitk.Transform) -> np.ndarray:
    """Map ``(N, 2)`` MRI physical points into PLI physical space with a registration transform."""
    return np.array([transform.TransformPoint((float(x), float(y))) for x, y in points_mm])


def crop_physical(img: sitk.Image, x0: float, x1: float, y0: float, y1: float) -> tuple[np.ndarray, list[float]]:
    """Native-resolution crop of ``img`` for the physical box ``[x0, x1] x [y0, y1]`` (mm): ``(array, extent)``."""
    i0, j0 = img.TransformPhysicalPointToIndex((x0, y0))
    i1, j1 = img.TransformPhysicalPointToIndex((x1, y1))
    nx, ny = img.GetSize()
    i0, i1 = sorted((max(0, min(nx - 1, i0)), max(0, min(nx - 1, i1))))
    j0, j1 = sorted((max(0, min(ny - 1, j0)), max(0, min(ny - 1, j1))))
    crop = img[i0 : i1 + 1, j0 : j1 + 1]
    return sitk.GetArrayFromImage(crop).astype(np.float32), image_extent(crop)


def save_fullres_contour_figure(
    pli_overview: sitk.Image,
    pli_full: sitk.Image,
    mapped_contours: dict[str, list[np.ndarray]],
    windows: dict[str, tuple[float, float, float, float]],
    output_path: Path,
    landmarks_pli: pd.DataFrame | None = None,
) -> Path:
    """Overview (subsampled PLI) plus native-resolution windows, with MRI contours mapped by each method.

    ``mapped_contours`` maps a method to its list of ``(N, 2)`` PLI-space polylines; ``windows`` are PLI-space boxes.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_win = len(windows)
    fig = plt.figure(figsize=(7 * max(2, n_win), 13))
    grid = fig.add_gridspec(2, n_win)
    panels = [(fig.add_subplot(grid[0, :]), None, "Overview: PLI (25x display) with mapped MRI iso-contours (25 % and 50 % of MRI intensity)")]
    panels += [(fig.add_subplot(grid[1, k]), box, f"{name} (native PLI, 0.004 mm/px)") for k, (name, box) in enumerate(windows.items())]
    for ax, box, title in panels:
        if box is None:
            arr = sitk.GetArrayFromImage(pli_overview).astype(np.float32)
            extent = image_extent(pli_overview)
        else:
            arr, extent = crop_physical(pli_full, *box)
        ax.imshow(normalize(arr), cmap="gray", vmin=0, vmax=1, extent=extent, interpolation="antialiased")
        for method, lines in mapped_contours.items():
            st = CONTOUR_STYLE.get(method, {"color": "white", "linestyle": "-", "label": method})
            for k, line in enumerate(lines):
                ax.plot(line[:, 0], line[:, 1], color=st["color"], linestyle=st["linestyle"], linewidth=1.4,
                        label=st["label"] if k == 0 else None)
        if landmarks_pli is not None:
            ax.scatter(landmarks_pli["x_mm"], landmarks_pli["y_mm"], marker="x", s=70, linewidths=2, color="#ffd400",
                       label="PLI landmarks (Claude)", zorder=5)
        if box is not None:
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[3], box[2])
        else:
            for name, (x0, x1, y0, y1) in windows.items():
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="white", linewidth=1.2))
                ax.text(x0, y0 - 0.3, name, color="white", fontsize=9)
            ax.legend(loc="lower left", fontsize=9, framealpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.tick_params(labelsize=7)
    fig.suptitle("Task 8: MRI iso-contours mapped into native PLI space by each registration (x / y in PLI mm)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=110)
    plt.close(fig)
    return output_path
