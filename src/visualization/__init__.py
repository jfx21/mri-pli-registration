"""Task 8 visualization package: comparison panels (side by side, overlay, checkerboard, contours) and figures."""

from .figures import (
    DEFAULT_ROIS,
    METHOD_LABELS,
    load_registration_transforms,
    save_method_comparison,
    save_zoom_comparison,
)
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
    "DEFAULT_ROIS",
    "DisplayPair",
    "METHOD_LABELS",
    "MRI_RED",
    "PLI_CYAN",
    "checkerboard",
    "checkerboard_mask",
    "contour_rgb",
    "display_pair",
    "image_extent",
    "load_registration_transforms",
    "mask_outline",
    "normalize",
    "overlay_rgb",
    "save_method_comparison",
    "save_zoom_comparison",
    "structure_edges",
]
