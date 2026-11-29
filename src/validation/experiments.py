"""Task 7 experiment definitions (lists of ``ExperimentConfig``) and result summaries.

* A - repeatability (multithreaded vs single-threaded) and the Affine iteration limit
* B - PLI subsampling level used as the moving image (100x / 50x / 25x)
"""

from __future__ import annotations

import pandas as pd

from .sensitivity import ExperimentConfig

SCORE_COLUMNS = ["tre_point_mean_mm", "tre_point_claude_mm", "tre_point_contributor2_mm", "dice", "assd_mm"]


def repeatability_configs(n_repeats: int = 5) -> list[ExperimentConfig]:
    """A1: the default pipeline repeated with all threads and with one thread."""
    configs = []
    for threads, tag in ((None, "multithread"), (1, "single_thread")):
        configs += [ExperimentConfig("A1_repeatability", label=f"{tag}_{k}", threads=threads) for k in range(n_repeats)]
    return configs


def affine_iteration_configs(iterations: tuple[int, ...] = (300, 1000, 3000)) -> list[ExperimentConfig]:
    """A2: Affine iteration limit (single-threaded so that only the limit changes)."""
    return [
        ExperimentConfig(
            "A2_affine_iterations",
            label=f"affine_iter_{n}",
            baseline_overrides={"affine": {"number_of_iterations": n}},
            threads=1,
        )
        for n in iterations
    ]


def resolution_configs(levels: tuple[str, ...] = ("low_mri_matched", "medium", "high")) -> list[ExperimentConfig]:
    """B: register each PLI subsampling level (single-threaded, so only the level changes)."""
    return [ExperimentConfig("B_resolution", label=level, level=level, threads=1) for level in levels]


def repeatability_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Per threading mode and method: spread (max - min) and std of every score over the repeats."""
    df = results[results["experiment"] == "A1_repeatability"].copy()
    df["mode"] = df["label"].str.rsplit("_", n=1).str[0]
    agg = df.groupby(["mode", "method"])[SCORE_COLUMNS].agg(["mean", "std", "min", "max"])
    out = pd.DataFrame(index=agg.index)
    for col in SCORE_COLUMNS:
        out[f"{col}_mean"] = agg[(col, "mean")]
        out[f"{col}_range"] = agg[(col, "max")] - agg[(col, "min")]
    return out.reset_index()


def ranking_table(results: pd.DataFrame, score: str = "tre_point_mean_mm") -> pd.DataFrame:
    """One row per run (experiment, label): ``score`` per method and the SyN - B-Spline / Affine - B-Spline margins.

    A positive ``syn_minus_bspline`` means B-Spline has the lower (better) TRE in that run.
    """
    wide = results.pivot_table(index=["experiment", "label"], columns="method", values=score).reset_index()
    wide.columns.name = None
    if {"syn", "bspline"} <= set(wide.columns):
        wide["syn_minus_bspline"] = wide["syn"] - wide["bspline"]
    if {"affine", "bspline"} <= set(wide.columns):
        wide["affine_minus_bspline"] = wide["affine"] - wide["bspline"]
    return wide
