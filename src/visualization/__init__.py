"""Task 8 visualization package: comparison panels (side by side, overlay, checkerboard, contours)."""

from .panels import (
    MRI_RED,
    PLI_CYAN,
    DisplayPair,
    checkerboard,
    checkerboard_mask,
    contour_rgb,
    display_pair,
    image_extent,
    mask_outline,
    normalize,
    overlay_rgb,
    structure_edges,
)

__all__ = [
    "MRI_RED",
    "PLI_CYAN",
    "DisplayPair",
    "checkerboard",
    "checkerboard_mask",
    "contour_rgb",
    "display_pair",
    "image_extent",
    "mask_outline",
    "normalize",
    "overlay_rgb",
    "structure_edges",
]
