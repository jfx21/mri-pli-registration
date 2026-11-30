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
    fig, axes = plt.subplots(1, len(mapped_segs), figsize=(5.4 * len(mapped_segs), 5.0), squeeze=False)
    for ax, (name, seg) in zip(axes[0], mapped_segs.items()):
        _show(ax, mri_on_grid, name)
        ax.contour(xs, ys, regions[name].astype(float), levels=[0.5], colors="lightgray", linewidths=0.8)
        ax.contour(xs, ys, fixed_seg.astype(float), levels=[0.5], colors="red", linewidths=1.2)
        ax.contour(xs, ys, seg.astype(float), levels=[0.5], colors="cyan", linewidths=1.2)
    fig.suptitle("Corpus callosum / white-matter band: MRI segmentation (red) vs mapped PLI segmentation (cyan); "
                 "gray = compared region", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Task 7 sensitivity figures
# ---------------------------------------------------------------------------
# Categorical slots 1-3 (validated: CVD dE >= 12.6, normal dE >= 28.1); slots 2-3 are below 3:1 contrast on white,
# so series also differ by marker shape and the notebook shows every plotted value in a table.
METHOD_STYLE = {
    "rigid": {"color": "#8a8a8a", "marker": "v", "label": "Rigid"},
    "affine": {"color": "#257de0", "marker": "o", "label": "Affine"},
    "bspline": {"color": "#f47230", "marker": "s", "label": "B-Spline"},
    "syn": {"color": "#00b894", "marker": "D", "label": "SyN"},
}
CONFIG_COLORS = {"default": "#257de0", "candidate": "#f47230"}
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style_axes(ax) -> None:
    ax.grid(axis="both", color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save_noise_band_figure(
    runs: dict[str, pd.DataFrame],
    output_path: Path,
    methods: tuple[str, ...] = ("rigid", "affine", "bspline", "syn"),
) -> Path:
    """TRE of every jitter run per method, one dot cloud per configuration (e.g. default vs candidate), medians as bars."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.34
    for k, (name, df) in enumerate(runs.items()):
        color = CONFIG_COLORS.get(name, TEXT_SECONDARY)
        offset = (k - (len(runs) - 1) / 2) * width
        for i, m in enumerate(methods):
            v = df.loc[(df["method"] == m) & (~df["failed"]), "tre_point_mean_mm"].to_numpy()
            x = i + offset + rng.uniform(-0.07, 0.07, v.size)
            ax.scatter(x, v, s=36, color=color, alpha=0.75, edgecolors="white", linewidths=0.6, zorder=3,
                       label=f"{name} ({v.size} runs per method)" if i == 0 else None)
            med = float(np.median(v))
            ax.plot([i + offset - 0.13, i + offset + 0.13], [med, med], color="#1f1f1f", linewidth=2, zorder=4)
            ax.text(i + offset + 0.15, med, f"{med:.2f}", va="center", fontsize=8, color="#1f1f1f")
    ax.set_xticks(range(len(methods)), [METHOD_STYLE[m]["label"] for m in methods])
    ax.set_ylabel("Mean TRE, well-defined landmarks [mm]")
    ax.set_title("Run-to-run spread under negligible start jitter (black bar = median; lower is better)", fontsize=10)
    _style_axes(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_perturbation_figure(
    summary: pd.DataFrame,
    output_path: Path,
    methods: tuple[str, ...] = ("rigid", "affine", "bspline", "syn"),
) -> Path:
    """Heatmap of the median TRE per start offset (rows) and method (columns), value in every cell."""
    from matplotlib.colors import LinearSegmentedColormap

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = summary.pivot_table(index="label", columns="method", values="tre_median_mm", sort=False)[list(methods)]
    failed = summary.pivot_table(index="label", columns="method", values="n_failed", sort=False)[list(methods)]
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_BLUE)
    values = table.to_numpy(dtype=float)
    vmax = float(np.nanpercentile(values, 95))
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(table) + 1.6))
    im = ax.imshow(values, cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto")
    for (r, c), v in np.ndenumerate(values):
        rgba = cmap(min(v / vmax, 1.0)) if np.isfinite(v) else (1.0, 1.0, 1.0, 1.0)
        luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        n_f = int(failed.to_numpy()[r, c])
        text = (f"{v:.2f}" if np.isfinite(v) else "-") + (f" ({n_f}F)" if n_f else "")
        ax.text(c, r, text, ha="center", va="center", fontsize=7.5, color="white" if luminance < 0.5 else "#1f1f1f")
    ax.set_xticks(range(len(methods)), [METHOD_STYLE[m]["label"] for m in methods])
    ax.set_yticks(range(len(table)), table.index, fontsize=8)
    ax.set_title("Median TRE [mm] after a wrong Rigid start (5 jitter runs each; F = failed runs)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04, label="median TRE [mm]")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_hyperparameter_figure(
    summary: pd.DataFrame,
    output_path: Path,
    methods: tuple[str, ...] = ("affine", "bspline", "syn"),
) -> Path:
    """Change of the median TRE vs the defaults (paired jitter seeds) for every hyperparameter setting."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = summary.pivot_table(index="label", columns="method", values="delta_median_mm", sort=False)[list(methods)]
    fig, ax = plt.subplots(figsize=(8.5, 0.38 * len(table) + 1.4))
    y = np.arange(len(table))
    for k, m in enumerate(methods):
        st = METHOD_STYLE[m]
        ax.scatter(table[m].to_numpy(), y + (k - 1) * 0.18, s=40, color=st["color"], marker=st["marker"],
                   edgecolors="white", linewidths=0.6, label=st["label"], zorder=3)
    ax.axvline(0.0, color=TEXT_SECONDARY, linewidth=1.0, zorder=2)
    ax.set_yticks(y, table.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Change of median TRE vs defaults [mm]  (negative = better)")
    ax.set_title("One-at-a-time hyperparameter changes (5 paired jitter runs each)", fontsize=10)
    _style_axes(ax)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_setting_runs_figure(
    results: pd.DataFrame,
    output_path: Path,
    methods: tuple[str, ...] = ("affine", "bspline", "syn"),
    title: str = "TRE per run for each setting (dots = jitter runs, bar = median; lower is better)",
    clip_mm: float = 5.0,
) -> Path:
    """One panel per method; rows = settings (``label``), dots = individual runs, black bar = median.

    Values above ``clip_mm`` are drawn at the panel edge with a ">" marker and counted in the row label.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(dict.fromkeys(results["label"]))
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 0.55 * len(labels) + 1.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], methods):
        st = METHOD_STYLE[m]
        for i, lab in enumerate(labels):
            v = results.loc[(results["label"] == lab) & (results["method"] == m), "tre_point_mean_mm"].to_numpy(dtype=float)
            failed = int(np.isnan(v).sum())
            v = v[np.isfinite(v)]
            inside, outside = v[v <= clip_mm], v[v > clip_mm]
            ax.scatter(inside, i + rng.uniform(-0.12, 0.12, inside.size), s=30, color=st["color"], marker=st["marker"],
                       alpha=0.7, edgecolors="white", linewidths=0.5, zorder=3)
            if outside.size:
                ax.scatter(np.full(outside.size, clip_mm), i + rng.uniform(-0.12, 0.12, outside.size), s=40, marker=">",
                           color="#1f1f1f", zorder=3)
            if v.size:
                med = float(np.median(v))
                ax.plot([min(med, clip_mm)] * 2, [i - 0.3, i + 0.3], color="#1f1f1f", linewidth=2.2, zorder=4)
                ax.text(clip_mm * 1.02, i, f"{med:.2f}" + (f"  ({outside.size}>{clip_mm:g})" if outside.size else "")
                        + (f"  [{failed}F]" if failed else ""), va="center", fontsize=8, color="#1f1f1f")
        ax.set_xlim(0, clip_mm)
        ax.set_title(st["label"], fontsize=11)
        ax.set_xlabel("Mean TRE, well-defined landmarks [mm]")
        _style_axes(ax)
    axes[0, 0].set_yticks(range(len(labels)), labels, fontsize=9)
    axes[0, 0].invert_yaxis()
    fig.suptitle(title, fontsize=11)
    plt.tight_layout(rect=(0, 0, 0.97, 0.95))
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path
