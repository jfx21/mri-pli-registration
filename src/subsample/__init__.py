"""Task 3 subsampling package for multi-resolution PLI pyramid generation."""

from .contract import update_subsampling_contract
from .pyramid import (
    DEFAULT_LEVELS,
    SubsampleLevelSpec,
    generate_subsampling_pyramid,
    subsample_pli_image,
)
from .qc import save_subsampling_qc_figure

__all__ = [
    "DEFAULT_LEVELS",
    "SubsampleLevelSpec",
    "generate_subsampling_pyramid",
    "save_subsampling_qc_figure",
    "subsample_pli_image",
    "update_subsampling_contract",
]
