"""Task 6 landmark protocol and landmark file I/O.

Landmarks are placed independently on the MRI and on the *unregistered* PLI (native PLI physical space), so no
registration result is used to place them. Coordinates are physical millimeters in each image's own centered 2D frame
(the frames the transforms map between: a transform maps an MRI point to the corresponding PLI point).

Raters (column ``rater``):

* ``claude``       - primary annotation, read off zoomed native-image crops with a 0.5 mm grid (option B in Task 6)
* ``contributor2`` - one independent manual session by Contributor 2 (point-and-click), kept to estimate the
  inter-rater landmark localization error, which bounds how small a measurable TRE can be

Known limitation: the primary rater also wrote the registration code; the landmarks were placed on unregistered
images only, and the second rater is used as a check.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LANDMARK_COLUMNS = ["landmark_id", "rater", "x_mm", "y_mm"]
PRIMARY_RATER = "claude"
SECONDARY_RATER = "contributor2"

RELIABILITY_POINT = "point"  # well-defined in both images (tip, corner, spot center)
RELIABILITY_EDGE = "edge"  # position along an edge or a shape end is ambiguous in PLI (~2 mm between raters)


@dataclass(frozen=True)
class LandmarkSpec:
    """One protocol landmark (x to the right, y downward as displayed)."""

    landmark_id: str
    description: str
    reliability: str


LANDMARK_PROTOCOL: tuple[LandmarkSpec, ...] = (
    LandmarkSpec(
        "L02_cc_top_midline",
        "Upper edge of the corpus callosum on the midline (lowest point of the dark gap above it).",
        RELIABILITY_POINT,
    ),
    LandmarkSpec(
        "L03_gap_left_end",
        "Left end of the dark gap on top of the corpus callosum (no sharp end in PLI).",
        RELIABILITY_EDGE,
    ),
    LandmarkSpec(
        "L05_loop_left_tip",
        "Leftmost tip of the large dark loop (inner edge of its rim).",
        RELIABILITY_POINT,
    ),
    LandmarkSpec(
        "L06_loop_right_tip",
        "Rightmost tip of the large dark loop (inner edge of its rim).",
        RELIABILITY_POINT,
    ),
    LandmarkSpec(
        "L07_loop_top_left",
        "Highest point of the left half of the dark loop (PLI loop is open upward: position along the edge is ambiguous).",
        RELIABILITY_EDGE,
    ),
    LandmarkSpec(
        "L08_loop_top_right",
        "Highest point of the right half of the dark loop (flat edge in PLI: position along the edge is ambiguous).",
        RELIABILITY_EDGE,
    ),
    LandmarkSpec(
        "L09_dark_spot_upper_left",
        "Center of the dark spot in the upper-left part of the tissue.",
        RELIABILITY_POINT,
    ),
)
# Dropped after the first annotation round (not identifiable in both images):
#   L01 bottom tip of the corpus callosum 'V'      - cut by the PLI image border
#   L04 right end of the dark gap                  - the gap has no end in PLI
#   L10 dark spot in the upper-right tissue        - not visible in the MRI


def protocol_frame() -> pd.DataFrame:
    """Landmark protocol as a table (one row per landmark)."""
    return pd.DataFrame(
        [{"landmark_id": s.landmark_id, "description": s.description, "reliability": s.reliability} for s in LANDMARK_PROTOCOL]
    )


def read_landmark_file(path: Path) -> pd.DataFrame:
    """Read one modality's landmark CSV and check it against the protocol."""
    df = pd.read_csv(Path(path))
    missing = set(LANDMARK_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}.")
    unknown = set(df["landmark_id"]) - {s.landmark_id for s in LANDMARK_PROTOCOL}
    if unknown:
        raise ValueError(f"{path}: landmarks not in the protocol: {sorted(unknown)}.")
    if df.duplicated(["landmark_id", "rater"]).any():
        raise ValueError(f"{path}: duplicated (landmark_id, rater) rows.")
    return df[LANDMARK_COLUMNS].reset_index(drop=True)


def paired_landmarks(mri_path: Path, pli_path: Path, rater: str = PRIMARY_RATER) -> pd.DataFrame:
    """MRI/PLI landmark pairs of one rater, with protocol reliability.

    Returns columns ``landmark_id, reliability, mri_x_mm, mri_y_mm, pli_x_mm, pli_y_mm`` in protocol order.
    """
    mri = read_landmark_file(mri_path)
    pli = read_landmark_file(pli_path)
    mri, pli = mri[mri["rater"] == rater], pli[pli["rater"] == rater]
    merged = mri.merge(pli, on=["landmark_id", "rater"], suffixes=("_mri", "_pli"))
    merged = protocol_frame()[["landmark_id", "reliability"]].merge(merged, on="landmark_id")
    return merged.rename(
        columns={"x_mm_mri": "mri_x_mm", "y_mm_mri": "mri_y_mm", "x_mm_pli": "pli_x_mm", "y_mm_pli": "pli_y_mm"}
    )[["landmark_id", "reliability", "mri_x_mm", "mri_y_mm", "pli_x_mm", "pli_y_mm"]].reset_index(drop=True)


def inter_rater_distances(path: Path, rater_a: str = PRIMARY_RATER, rater_b: str = SECONDARY_RATER) -> pd.DataFrame:
    """Per-landmark distance (mm) between two raters in one modality (landmarks placed by both)."""
    df = read_landmark_file(path)
    a, b = df[df["rater"] == rater_a], df[df["rater"] == rater_b]
    merged = a.merge(b, on="landmark_id", suffixes=("_a", "_b"))
    merged["distance_mm"] = ((merged["x_mm_a"] - merged["x_mm_b"]) ** 2 + (merged["y_mm_a"] - merged["y_mm_b"]) ** 2) ** 0.5
    merged = protocol_frame()[["landmark_id", "reliability"]].merge(merged, on="landmark_id")
    return merged[["landmark_id", "reliability", "distance_mm"]].reset_index(drop=True)
