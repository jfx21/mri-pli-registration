"""Task 6 validation package: landmark protocol and I/O, target registration error, overlap metrics, figures, contract update."""

from .contract import update_validation_contract
from .landmarks import (
    LANDMARK_COLUMNS,
    LANDMARK_PROTOCOL,
    PRIMARY_RATER,
    RELIABILITY_EDGE,
    RELIABILITY_POINT,
    SECONDARY_RATER,
    LandmarkSpec,
    inter_rater_distances,
    paired_landmarks,
    protocol_frame,
    read_landmark_file,
)
from .overlap import (
    compare_overlap,
    dice,
    field_of_view_mask,
    map_mask,
    overlap_metrics,
    segment_bright_structure,
    surface_distances,
)
from .qc import save_landmark_figure, save_overlap_figure, save_tre_figure
from .tre import compare_tre, landmark_tre, summarize_tre

__all__ = [
    "LANDMARK_COLUMNS",
    "LANDMARK_PROTOCOL",
    "LandmarkSpec",
    "PRIMARY_RATER",
    "RELIABILITY_EDGE",
    "RELIABILITY_POINT",
    "SECONDARY_RATER",
    "compare_overlap",
    "compare_tre",
    "dice",
    "field_of_view_mask",
    "inter_rater_distances",
    "landmark_tre",
    "map_mask",
    "overlap_metrics",
    "paired_landmarks",
    "protocol_frame",
    "read_landmark_file",
    "save_landmark_figure",
    "save_overlap_figure",
    "save_tre_figure",
    "segment_bright_structure",
    "summarize_tre",
    "surface_distances",
    "update_validation_contract",
]
