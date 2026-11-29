"""Task 8 building blocks: MRI / registered PLI on a common display grid and four comparison panels.

All panels work in MRI physical space on a fine display grid covering the MRI field of view (default 0.1 mm), with
the full-resolution PLI mapped by a registration transform (anti-aliased, see ``warp_to_fixed_space``):

* side by side  - the two images in the same physical frame and scale
* overlay       - red = MRI, cyan = PLI, white = both bright
* checkerboard  - alternating MRI / PLI tiles; misalignment shows as broken structures at tile borders
* contours      - MRI structure edges drawn on the PLI
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage import feature

from src.registration import fixed_space_grid, warp_to_fixed_space

MRI_RED = (1.0, 0.0, 0.0)
PLI_CYAN = (0.0, 1.0, 1.0)


@dataclass
class DisplayPair:
    """MRI and one registered PLI on the same display grid (``[y, x]`` arrays scaled to ``[0, 1]``)."""

    mri: np.ndarray
    pli: np.ndarray
    extent: list[float]  # imshow extent [left, right, bottom, top] in mm
    spacing_mm: float
    mri_mask: np.ndarray | None = None  # MRI tissue mask on the display grid (when given)


def image_extent(img: sitk.Image) -> list[float]:
    """imshow extent ``[left, right, bottom, top]`` in physical mm (identity direction, y downward)."""
    (ox, oy), (sx, sy), (nx, ny) = img.GetOrigin(), img.GetSpacing(), img.GetSize()
    return [ox - sx / 2, ox + (nx - 0.5) * sx, oy + (ny - 0.5) * sy, oy - sy / 2]


def normalize(arr: np.ndarray, mask: np.ndarray | None = None, percentile: float = 99.0) -> np.ndarray:
    """Scale to ``[0, 1]`` by the given percentile of the (masked, nonzero) values; clip above."""
    values = arr[mask] if mask is not None else arr
    values = values[values > 0]
    hi = float(np.percentile(values, percentile)) if values.size else 0.0
    return np.clip(arr / hi, 0.0, 1.0) if hi > 0 else np.zeros_like(arr, dtype=float)


def display_pair(
    mri: sitk.Image,
    pli: sitk.Image,
    transform: sitk.Transform,
    spacing_mm: float = 0.1,
    mri_mask: sitk.Image | None = None,
) -> DisplayPair:
    """MRI (linear upsampling) and PLI mapped with ``transform`` on a ``spacing_mm`` grid over the MRI field of view.

    Intensities are normalized inside the MRI mask (when given) so that both images use the same reference region.
    """
    grid = fixed_space_grid(mri, spacing_mm)
    identity = sitk.Transform(2, sitk.sitkIdentity)
    mri_arr = sitk.GetArrayFromImage(sitk.Resample(sitk.Cast(mri, sitk.sitkFloat32), grid, identity, sitk.sitkLinear, 0.0))
    pli_arr = sitk.GetArrayFromImage(warp_to_fixed_space(pli, mri, transform, spacing_mm=spacing_mm))
    mask_arr = None
    if mri_mask is not None:
        mask_arr = sitk.GetArrayFromImage(sitk.Resample(mri_mask, grid, identity, sitk.sitkNearestNeighbor, 0)) > 0
    return DisplayPair(normalize(mri_arr, mask_arr), normalize(pli_arr, mask_arr), image_extent(grid), float(spacing_mm), mask_arr)


def overlay_rgb(mri: np.ndarray, pli: np.ndarray) -> np.ndarray:
    """Red (MRI) + cyan (PLI) composite; both bright = white, both dark = black."""
    rgb = np.zeros((*mri.shape, 3), dtype=np.float32)
    rgb[..., 0] = np.clip(mri, 0.0, 1.0)
    rgb[..., 1] = np.clip(pli, 0.0, 1.0)
    rgb[..., 2] = np.clip(pli, 0.0, 1.0)
    return rgb


def checkerboard_mask(shape: tuple[int, int], tile_px: int) -> np.ndarray:
    """Boolean ``[y, x]`` pattern: True on tiles taken from the first image (top-left tile is True)."""
    if tile_px < 1:
        raise ValueError("tile_px must be >= 1.")
    yy, xx = np.indices(shape)
    return ((yy // tile_px) + (xx // tile_px)) % 2 == 0


def checkerboard(mri: np.ndarray, pli: np.ndarray, tile_mm: float, spacing_mm: float) -> np.ndarray:
    """Grayscale checkerboard of two same-shape images with square tiles of ``tile_mm``."""
    if mri.shape != pli.shape:
        raise ValueError(f"Shapes differ: {mri.shape} vs {pli.shape}.")
    tile_px = max(1, int(round(tile_mm / spacing_mm)))
    return np.where(checkerboard_mask(mri.shape, tile_px), mri, pli)


def structure_edges(
    img: np.ndarray,
    sigma_px: float = 3.0,
    low: float = 0.1,
    high: float = 0.25,
    within: np.ndarray | None = None,
    margin_px: int = 6,
) -> np.ndarray:
    """Canny edges of a normalized image, used as MRI contours.

    ``within`` (boolean ``[y, x]``) keeps only edges at least ``margin_px`` inside that region, so the border of the
    image / tissue mask is not drawn as an anatomical structure.
    """
    edges = feature.canny(img.astype(float), sigma=sigma_px, low_threshold=low, high_threshold=high)
    if within is not None:
        edges &= ndi.binary_erosion(within, iterations=max(1, margin_px), border_value=0)
    return edges


def mask_outline(mask: np.ndarray) -> np.ndarray:
    """One-pixel outline of a boolean mask."""
    return mask & ~ndi.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)


def contour_rgb(background: np.ndarray, edges: np.ndarray, color: tuple[float, float, float] = MRI_RED,
                thicken_px: int = 1) -> np.ndarray:
    """Grayscale ``background`` as RGB with ``edges`` painted in ``color`` (optionally dilated for visibility)."""
    rgb = np.repeat(np.clip(background, 0.0, 1.0)[..., None], 3, axis=2).astype(np.float32)
    if thicken_px > 0:
        edges = ndi.binary_dilation(edges, iterations=thicken_px)
    rgb[edges] = color
    return rgb
