"""Task 7 experiment definitions (lists of ``ExperimentConfig``) and result summaries.

Single registrations are not representative: a physically negligible change of the start pose (~1e-6 deg / mm) can
move the result by tenths of a millimeter of TRE. Every setting in B-D is therefore run as a jitter ensemble
(``with_jitter``) and summarized by its median and range; A3 measures that noise band for the default pipeline.

* A - repeatability (multithreaded vs single-threaded), the Affine iteration limit, and the start-jitter noise band
* B - PLI subsampling level used as the moving image (100x / 50x / 25x)
* C - wrong Rigid starting pose (rotation / translation offsets) and recovery of the result
* D - hyperparameters: Rigid / Affine (learning rate, histogram bins, Affine iterations), B-Spline control-point
  spacing, SyN update / total field smoothing
* E - candidate configuration combining the best D settings, on the same 20 jitters as A3 (defaults stay unchanged)
* F - similarity metric driving the registration (Task 9): SimpleITK stages and SyN, vs the Mattes MI default
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .sensitivity import ExperimentConfig, Perturbation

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


def with_jitter(configs: list[ExperimentConfig], n: int) -> list[ExperimentConfig]:
    """Expand every configuration into an ensemble of ``n`` start-jitter members (seeds 0..n-1)."""
    return [replace(cfg, jitter=k) for cfg in configs for k in range(n)]


def jitter_noise_configs(n: int = 20) -> list[ExperimentConfig]:
    """A3: the default pipeline (single-threaded) under ``n`` negligible start jitters: the noise band of every method."""
    return with_jitter([ExperimentConfig("A3_start_jitter", label="default", threads=1)], n)


def ensemble_summary(results: pd.DataFrame, score: str = "tre_point_mean_mm") -> pd.DataFrame:
    """Per (experiment, label, method): number of runs / failures and median, quartiles, min, max of ``score``."""
    grouped = results.groupby(["experiment", "label", "method"], sort=False)
    out = grouped.agg(
        n_runs=("failed", "size"),
        n_failed=("failed", "sum"),
        median=(score, "median"),
        q25=(score, lambda v: v.quantile(0.25)),
        q75=(score, lambda v: v.quantile(0.75)),
        min=(score, "min"),
        max=(score, "max"),
        dice_median=("dice", "median"),
    ).reset_index()
    out["n_failed"] = out["n_failed"].astype(int)
    return out


def noise_band(noise_results: pd.DataFrame, score: str = "tre_point_mean_mm") -> pd.DataFrame:
    """Per method: min / median / max of ``score`` over the A3 start-jitter runs."""
    return noise_results.groupby("method")[score].agg(["min", "median", "max"]).rename(
        columns={"min": "band_min", "median": "band_median", "max": "band_max"}
    )


def resolution_configs(levels: tuple[str, ...] = ("low_mri_matched", "medium", "high")) -> list[ExperimentConfig]:
    """B: register each PLI subsampling level (single-threaded, so only the level changes)."""
    return [ExperimentConfig("B_resolution", label=level, level=level, threads=1) for level in levels]


def perturbation_configs(
    rotations_deg: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0),
    translations_mm: tuple[float, ...] = (1.0, 2.0, 4.0),
    combined: tuple[tuple[float, float, float], ...] = ((5.0, 1.0, 1.0), (10.0, 2.0, -2.0), (-10.0, -2.0, 2.0), (15.0, 3.0, 3.0)),
) -> list[ExperimentConfig]:
    """C: start-pose offsets: rotations (both signs), translations along +-x / +-y, and combined offsets."""
    perts = []
    perts += [Perturbation(sign * r, 0.0, 0.0) for r in rotations_deg for sign in (1.0, -1.0)]
    perts += [Perturbation(0.0, dx * t, dy * t) for t in translations_mm for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    perts += [Perturbation(*c) for c in combined]
    configs = []
    for pert in perts:
        label = f"rot{pert.rotation_deg:+g}_tx{pert.tx_mm:+g}_ty{pert.ty_mm:+g}"
        configs.append(ExperimentConfig("C_perturbation", label=label, perturbation=pert, threads=1))
    return configs


def perturbation_summary(results: pd.DataFrame, noise_results: pd.DataFrame, margin_mm: float = 0.05) -> pd.DataFrame:
    """Per start offset and method: median TRE, change vs the A3 noise median, and the fraction of ensemble runs that
    recovered, i.e. did not fail and ended no worse than an unperturbed start can (TRE <= A3 band max + ``margin_mm``).
    """
    band = noise_band(noise_results)
    df = results[results["experiment"] == "C_perturbation"].copy()
    df = df.join(band, on="method")
    df["recovered"] = (~df["failed"]) & (df["tre_point_mean_mm"] <= df["band_max"] + margin_mm)
    df["initial_offset_mm"] = (df["tx_mm"] ** 2 + df["ty_mm"] ** 2) ** 0.5
    out = df.groupby(["label", "method"], sort=False).agg(
        rotation_deg=("rotation_deg", "first"),
        offset_mm=("initial_offset_mm", "first"),
        n_runs=("failed", "size"),
        n_failed=("failed", "sum"),
        tre_median_mm=("tre_point_mean_mm", "median"),
        band_median_mm=("band_median", "first"),
        fraction_recovered=("recovered", "mean"),
    ).reset_index()
    out["delta_median_mm"] = out["tre_median_mm"] - out["band_median_mm"]
    return out


def hyperparameter_configs() -> list[ExperimentConfig]:
    """D: one-at-a-time hyperparameter changes vs the defaults (single-threaded; combine with ``with_jitter``).

    With the same jitter seeds as A3, the settings that only change a deformable stage reuse exactly the same Rigid /
    Affine results, so their effect is measured on paired runs.
    """
    settings: list[tuple[str, dict, dict]] = [
        ("affine_lr_0.25", {"affine": {"learning_rate": 0.25}}, {}),
        ("affine_lr_1.0", {"affine": {"learning_rate": 1.0}}, {}),
        ("affine_iter_1000", {"affine": {"number_of_iterations": 1000}}, {}),
        ("bins_32", {"rigid": {"number_of_histogram_bins": 32}, "affine": {"number_of_histogram_bins": 32}}, {}),
        ("bins_64", {"rigid": {"number_of_histogram_bins": 64}, "affine": {"number_of_histogram_bins": 64}}, {}),
        ("bspline_spacing_5", {}, {"bspline": {"control_point_spacing_mm": 5.0}}),
        ("bspline_spacing_7.5", {}, {"bspline": {"control_point_spacing_mm": 7.5}}),
        ("bspline_spacing_15", {}, {"bspline": {"control_point_spacing_mm": 15.0}}),
        ("bspline_spacing_20", {}, {"bspline": {"control_point_spacing_mm": 20.0}}),
        ("syn_flow_sigma_1.5", {}, {"syn": {"flow_sigma": 1.5}}),
        ("syn_flow_sigma_6", {}, {"syn": {"flow_sigma": 6.0}}),
        ("syn_total_sigma_0.5", {}, {"syn": {"total_sigma": 0.5}}),
        ("syn_total_sigma_1", {}, {"syn": {"total_sigma": 1.0}}),
    ]
    return [
        ExperimentConfig("D_hyperparameters", label=label, baseline_overrides=b, deformable_overrides=d, threads=1)
        for label, b, d in settings
    ]


RECOMMENDED_BASELINE_OVERRIDES = {"rigid": {"number_of_histogram_bins": 32}, "affine": {"number_of_histogram_bins": 32}}
RECOMMENDED_DEFORMABLE_OVERRIDES = {"bspline": {"control_point_spacing_mm": 20.0}}


def recommended_configs(n: int = 20) -> list[ExperimentConfig]:
    """E: 32 histogram bins for Rigid / Affine and 20 mm B-Spline control-point spacing, as a ``n``-jitter ensemble."""
    return with_jitter(
        [ExperimentConfig("E_candidate", label="bins32_spacing20", baseline_overrides=RECOMMENDED_BASELINE_OVERRIDES,
                          deformable_overrides=RECOMMENDED_DEFORMABLE_OVERRIDES, threads=1)],
        n,
    )


SIMPLEITK_METRIC_SETTINGS = {
    "JointHistogramMutualInformation": "joint_histogram_mi",
    "Correlation": "correlation",
    "ANTSNeighborhoodCorrelation": "ants_neighborhood_cc",
}
SYN_METRIC_SETTINGS = {"CC": "syn_cc", "meansquares": "syn_meansquares"}


def similarity_metric_configs() -> list[ExperimentConfig]:
    """F: the similarity metric optimized during registration (single-threaded; combine with ``with_jitter``).

    ``default`` is the Mattes MI pipeline; ``simpleitk_<metric>`` changes the metric of Rigid, Affine and B-Spline
    together (SyN unchanged); ``syn_<metric>`` changes only the SyN metric (paired with the default linear stages).
    """
    configs = [ExperimentConfig("F_similarity_metric", label="default_mattes_mi", threads=1)]
    for metric, tag in SIMPLEITK_METRIC_SETTINGS.items():
        stage = {"metric": metric}
        configs.append(ExperimentConfig("F_similarity_metric", label=f"simpleitk_{tag}", threads=1,
                                        baseline_overrides={"rigid": stage, "affine": stage},
                                        deformable_overrides={"bspline": stage}))
    for metric, tag in SYN_METRIC_SETTINGS.items():
        configs.append(ExperimentConfig("F_similarity_metric", label=tag, threads=1,
                                        deformable_overrides={"syn": {"syn_metric": metric}}))
    return configs


def setting_summary(results: pd.DataFrame, noise_results: pd.DataFrame, n_reference: int | None = None) -> pd.DataFrame:
    """Per setting and method: median TRE / Dice next to the default's (A3 runs with the same jitter seeds).

    ``delta_median_mm`` < 0 means the setting lowers the typical TRE. ``n_reference`` limits the A3 reference to
    the first jitter seeds (default: as many seeds as the settings use).
    """
    seeds = sorted(results["jitter"].unique())
    n_ref = n_reference if n_reference is not None else len(seeds)
    ref = noise_results[noise_results["jitter"].isin(sorted(noise_results["jitter"].unique())[:n_ref])]
    ref_med = ref.groupby("method").agg(default_tre_median_mm=("tre_point_mean_mm", "median"), default_dice_median=("dice", "median"))
    out = results.groupby(["experiment", "label", "method"], sort=False).agg(
        n_runs=("failed", "size"),
        n_failed=("failed", "sum"),
        tre_median_mm=("tre_point_mean_mm", "median"),
        tre_min_mm=("tre_point_mean_mm", "min"),
        tre_max_mm=("tre_point_mean_mm", "max"),
        dice_median=("dice", "median"),
    ).reset_index().join(ref_med, on="method")
    out["delta_median_mm"] = out["tre_median_mm"] - out["default_tre_median_mm"]
    return out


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
