"""Task 6 target registration error (TRE) from MRI/PLI landmark pairs.

A registration transform maps a fixed MRI physical point to the corresponding moving PLI physical point (the
SimpleITK resampling convention used throughout the pipeline). For each landmark pair, the MRI landmark is mapped
with the transform and compared with the PLI landmark placed independently on the unregistered PLI:

    TRE_i = || T(p_mri_i) - p_pli_i ||   (mm, measured in PLI physical space)

This works for linear and deformable transforms alike (no inverse is needed). Because the PLI and MRI frames are both
in millimeters, TRE is directly comparable across methods. The inter-rater landmark distance bounds how small a TRE
can be measured meaningfully.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import SimpleITK as sitk


def landmark_tre(pairs: pd.DataFrame, transform: sitk.Transform) -> pd.DataFrame:
    """Per-landmark TRE (mm) of one transform; ``pairs`` comes from ``paired_landmarks``."""
    rows = []
    for r in pairs.itertuples(index=False):
        mapped = transform.TransformPoint((float(r.mri_x_mm), float(r.mri_y_mm)))
        dx, dy = mapped[0] - float(r.pli_x_mm), mapped[1] - float(r.pli_y_mm)
        rows.append(
            {
                "landmark_id": r.landmark_id,
                "reliability": r.reliability,
                "mapped_x_mm": mapped[0],
                "mapped_y_mm": mapped[1],
                "error_x_mm": dx,
                "error_y_mm": dy,
                "tre_mm": float(np.hypot(dx, dy)),
            }
        )
    return pd.DataFrame(rows)


def summarize_tre(per_landmark: pd.DataFrame) -> dict[str, float]:
    """Mean / median / max / RMS TRE over all landmarks and over the well-defined ('point') ones only."""
    out: dict[str, float] = {}
    for label, df in (("all", per_landmark), ("point", per_landmark[per_landmark["reliability"] == "point"])):
        t = df["tre_mm"].to_numpy(dtype=float)
        out[f"n_{label}"] = int(t.size)
        out[f"tre_mean_{label}_mm"] = float(t.mean()) if t.size else float("nan")
        out[f"tre_median_{label}_mm"] = float(np.median(t)) if t.size else float("nan")
        out[f"tre_max_{label}_mm"] = float(t.max()) if t.size else float("nan")
        out[f"tre_rms_{label}_mm"] = float(np.sqrt(np.mean(t**2))) if t.size else float("nan")
    return out


def compare_tre(pairs: pd.DataFrame, transforms: dict[str, sitk.Transform]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TRE for several transforms: ``(per_landmark_long, summary)``, one summary row per method."""
    per, summary = [], []
    for name, tx in transforms.items():
        df = landmark_tre(pairs, tx)
        df.insert(0, "method", name)
        per.append(df)
        summary.append({"method": name, **summarize_tre(df)})
    return pd.concat(per, ignore_index=True), pd.DataFrame(summary)
