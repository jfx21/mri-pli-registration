"""Task 7 sensitivity analysis: run the full registration chain under a controlled change and score it.

One experiment = Rigid -> Affine -> (B-Spline, SyN) with one change relative to the default pipeline:

* PLI subsampling level used as the moving image (``level``)
* a wrong starting pose for the Rigid stage (``perturbation``: extra rotation + translation added to the centered
  initializer; the images themselves are not modified)
* registration hyperparameters (``baseline_overrides`` / ``deformable_overrides``, validated like in Tasks 4B / 5)
* the number of threads (``threads``), to measure or remove multithreading run-to-run noise
* a numerically negligible start-pose jitter (``jitter``: seed of a ~1e-6 deg / mm offset), to sample the spread of
  results caused by the optimizer's sensitivity to bit-level differences (each setting is run as a small ensemble)

A stage that raises (e.g. no image overlap after a bad start) is recorded as failed (NaN scores) and the stages that
depend on it are skipped, so one failure never stops an experiment series.

Every method is scored with the Task 6 measures that the optimizers did not maximize (landmark TRE for both raters,
corpus callosum Dice / ASSD), plus the optimizer's own final metric, iterations, stop condition and runtime.
The defaults of the pipeline (Tasks 4A-6 results) are never modified; experiments only pass overrides.
"""

from __future__ import annotations

import math
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import SimpleITK as sitk

from src.preprocess.io_space import resolve_repo_path
from src.registration import (
    fixed_space_grid,
    register_affine,
    register_bspline,
    initial_rigid_transform,
    register_rigid,
    register_syn,
    resolve_baseline_parameters,
    resolve_deformable_parameters,
)

from .landmarks import PRIMARY_RATER, RELIABILITY_POINT, SECONDARY_RATER, paired_landmarks
from .overlap import compare_overlap, segment_bright_structure
from .tre import landmark_tre

METHODS = ("rigid", "affine", "bspline", "syn")


@dataclass(frozen=True)
class Perturbation:
    """Offset added to the Rigid starting pose (rotation about the initializer center, translation in mm)."""

    rotation_deg: float = 0.0
    tx_mm: float = 0.0
    ty_mm: float = 0.0

    @property
    def is_identity(self) -> bool:
        return self.rotation_deg == 0.0 and self.tx_mm == 0.0 and self.ty_mm == 0.0

    @property
    def magnitude_mm(self) -> float:
        return math.hypot(self.tx_mm, self.ty_mm)


@dataclass(frozen=True)
class ExperimentConfig:
    """One sensitivity run; every field left at its default reproduces the Task 4A-5 pipeline."""

    experiment: str
    label: str = "default"
    level: str = "low_mri_matched"
    perturbation: Perturbation = field(default_factory=Perturbation)
    baseline_overrides: dict[str, Any] = field(default_factory=dict)
    deformable_overrides: dict[str, Any] = field(default_factory=dict)
    deformable_methods: tuple[str, ...] = ("bspline", "syn")
    threads: int | None = None  # None = library default (all cores)
    jitter: int | None = None  # seed of a negligible start-pose offset (None = exact start)


@dataclass
class EvaluationContext:
    """Everything that stays fixed across experiments (loaded once)."""

    mri: sitk.Image
    mri_mask: sitk.Image
    pli_levels: dict[str, sitk.Image]
    pli_eval: sitk.Image
    pairs: dict[str, pd.DataFrame]
    mri_seg: sitk.Image
    pli_seg: sitk.Image
    overlap_grid: sitk.Image


def build_context(contract: dict[str, Any], repo_root: Path, eval_level: str = "high") -> EvaluationContext:
    """Load images, landmark pairs of both raters and the Task 6 segmentations from the contract."""
    pre, sub = contract["preprocessing"], contract["subsampling"]
    val = contract["validation_and_deformable"]
    mri = sitk.ReadImage(str(resolve_repo_path(pre["mri_processed_path"], repo_root)))
    mri_mask = sitk.ReadImage(str(resolve_repo_path(pre["mri_mask_processed_path"], repo_root)))
    levels = {lvl["name"]: sitk.ReadImage(str(resolve_repo_path(lvl["path"], repo_root))) for lvl in sub["levels"]}
    mri_lm = resolve_repo_path(val["landmarks_mri_path"], repo_root)
    pli_lm = resolve_repo_path(val["landmarks_pli_path"], repo_root)
    pli_eval = levels[eval_level]
    mri_seg, _ = segment_bright_structure(mri, roi=mri_mask, smoothing_mm=0.4, opening_mm=0.4)
    pli_seg, _ = segment_bright_structure(pli_eval, roi=None, smoothing_mm=0.3, opening_mm=0.3)
    return EvaluationContext(
        mri=mri,
        mri_mask=mri_mask,
        pli_levels=levels,
        pli_eval=pli_eval,
        pairs={rater: paired_landmarks(mri_lm, pli_lm, rater) for rater in (PRIMARY_RATER, SECONDARY_RATER)},
        mri_seg=mri_seg,
        pli_seg=pli_seg,
        overlap_grid=fixed_space_grid(mri, 0.1),
    )


@contextmanager
def thread_limit(threads: int | None) -> Iterator[None]:
    """Temporarily set the SimpleITK default number of threads (Rigid, Affine, B-Spline).

    ANTs (SyN) reads ``ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`` only once, at its first call in the process, and its
    result depends on the thread count. The variable is set here too, but it only takes effect if no ANTs call has
    happened yet; to make every SyN run comparable, set it once before the first experiment (see
    ``fix_ants_threads``).
    """
    if threads is None:
        yield
        return
    previous = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    previous_env = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(threads))
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(int(threads))
    try:
        yield
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(previous)
        if previous_env is None:
            os.environ.pop("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", None)
        else:
            os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = previous_env


def fix_ants_threads(threads: int = 1) -> None:
    """Pin the ANTs (ITK) thread count for the whole process; call before the first SyN registration.

    SimpleITK also reads the variable when its global default is first queried, so that default is initialized
    (to all cores) before the variable is set; SimpleITK stays multithreaded unless ``thread_limit`` is used.
    """
    sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(int(threads))


def perturbed_start(fixed: sitk.Image, moving: sitk.Image, rigid_params: dict[str, Any], perturbation: Perturbation) -> sitk.Euler2DTransform:
    """Centered Rigid start pose with ``perturbation`` added (angle and translation offsets)."""
    start = initial_rigid_transform(fixed, moving, rigid_params)
    tx, ty = start.GetTranslation()
    return sitk.Euler2DTransform(
        start.GetCenter(),
        start.GetAngle() + math.radians(perturbation.rotation_deg),
        (tx + perturbation.tx_mm, ty + perturbation.ty_mm),
    )


JITTER_SCALE = 1e-6  # deg for rotation, mm for translation: physically negligible


def jitter_offsets(seed: int) -> Perturbation:
    """Deterministic negligible start offset for ensemble member ``seed``."""
    rng = np.random.default_rng(10_000 + int(seed))
    r, tx, ty = rng.uniform(-JITTER_SCALE, JITTER_SCALE, size=3)
    return Perturbation(float(r), float(tx), float(ty))


def effective_perturbation(cfg: "ExperimentConfig") -> Perturbation:
    """The configured perturbation plus the jitter offset (if any)."""
    if cfg.jitter is None:
        return cfg.perturbation
    j = jitter_offsets(cfg.jitter)
    p = cfg.perturbation
    return Perturbation(p.rotation_deg + j.rotation_deg, p.tx_mm + j.tx_mm, p.ty_mm + j.ty_mm)


def _short_stop(stop: str) -> str:
    text = stop.split(":", 1)[-1].strip()
    return text[:80]


def register_chain(ctx: EvaluationContext, cfg: ExperimentConfig) -> dict[str, dict[str, Any]]:
    """Run Rigid -> Affine -> (B-Spline, SyN) for one configuration.

    Returns per method ``{"transform", "final_metric", "iterations", "stop", "runtime_s", "failed"}``
    (``transform`` is None for failed or skipped stages).
    """
    base = resolve_baseline_parameters(cfg.baseline_overrides)
    defo = resolve_deformable_parameters(cfg.deformable_overrides)
    unknown = set(cfg.deformable_methods) - {"bspline", "syn"}
    if unknown:
        raise ValueError(f"Unknown deformable methods: {sorted(unknown)}.")
    moving = ctx.pli_levels[cfg.level]
    pert = effective_perturbation(cfg)
    start = None if pert.is_identity else perturbed_start(ctx.mri, moving, base["rigid"], pert)
    mask = ctx.mri_mask if base["use_fixed_mask"] else None
    dmask = ctx.mri_mask if defo["use_fixed_mask"] else None

    def stage(fn) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            tx, history, stop = fn()
            return {"transform": tx, "final_metric": history[-1] if history else float("nan"), "iterations": len(history),
                    "stop": _short_stop(stop), "runtime_s": time.perf_counter() - t0, "failed": False}
        except RuntimeError as exc:
            # drop ITK object addresses such as '(000002060AEBE9F0)' so failure messages are reproducible
            msg = re.sub(r"\((?:0x)?[0-9A-Fa-f]{8,}\)", "", str(exc).strip().splitlines()[-1])[:80]
            return {"transform": None, "final_metric": float("nan"), "iterations": 0, "stop": f"FAILED: {msg}",
                    "runtime_s": time.perf_counter() - t0, "failed": True}

    def skipped(reason: str) -> dict[str, Any]:
        return {"transform": None, "final_metric": float("nan"), "iterations": 0, "stop": f"SKIPPED: {reason}",
                "runtime_s": 0.0, "failed": True}

    results: dict[str, dict[str, Any]] = {}
    with thread_limit(cfg.threads):
        results["rigid"] = stage(lambda: register_rigid(ctx.mri, moving, fixed_mask=mask, params=base["rigid"], initial_transform=start))
        rigid = results["rigid"]["transform"]
        results["affine"] = (
            stage(lambda: register_affine(ctx.mri, moving, rigid, fixed_mask=mask, params=base["affine"]))
            if rigid is not None else skipped("rigid failed")
        )
        affine = results["affine"]["transform"]
        if "bspline" in cfg.deformable_methods:
            results["bspline"] = (
                stage(lambda: register_bspline(ctx.mri, moving, affine, fixed_mask=dmask, params=defo["bspline"]))
                if affine is not None else skipped("affine failed")
            )
        if "syn" in cfg.deformable_methods:
            def _syn():
                tx, _ = register_syn(ctx.mri, moving, affine, fixed_mask=dmask, params=defo["syn"])
                return tx, [], "fixed iteration schedule"
            results["syn"] = stage(_syn) if affine is not None else skipped("affine failed")
            if not results["syn"]["failed"]:
                results["syn"]["iterations"] = int(sum(defo["syn"]["reg_iterations"]))
    return results


def run_experiment(ctx: EvaluationContext, cfg: ExperimentConfig) -> pd.DataFrame:
    """Run one configuration and return one row per method with all scores (NaN scores for failed stages)."""
    results = register_chain(ctx, cfg)
    eval_tx = {m: r["transform"] for m, r in results.items() if r["transform"] is not None}
    overlap = (
        compare_overlap(ctx.mri_seg, ctx.mri_mask, ctx.pli_seg, ctx.pli_eval, eval_tx, ctx.overlap_grid).set_index("method")
        if eval_tx else pd.DataFrame()
    )

    rows = []
    for method, r in results.items():
        row: dict[str, Any] = {
            "experiment": cfg.experiment,
            "label": cfg.label,
            "jitter": -1 if cfg.jitter is None else int(cfg.jitter),
            "level": cfg.level,
            "rotation_deg": cfg.perturbation.rotation_deg,
            "tx_mm": cfg.perturbation.tx_mm,
            "ty_mm": cfg.perturbation.ty_mm,
            "threads": cfg.threads if cfg.threads is not None else 0,
            "method": method,
            "failed": bool(r["failed"]),
        }
        for rater, pairs in ctx.pairs.items():
            if r["failed"]:
                row[f"tre_point_{rater}_mm"] = row[f"tre_all_{rater}_mm"] = float("nan")
                continue
            tre = landmark_tre(pairs, eval_tx[method])
            row[f"tre_point_{rater}_mm"] = float(tre.loc[tre["reliability"] == RELIABILITY_POINT, "tre_mm"].mean())
            row[f"tre_all_{rater}_mm"] = float(tre["tre_mm"].mean())
        row["tre_point_mean_mm"] = 0.5 * (row[f"tre_point_{PRIMARY_RATER}_mm"] + row[f"tre_point_{SECONDARY_RATER}_mm"])
        row["dice"] = float(overlap.loc[method, "dice"]) if method in overlap.index else float("nan")
        row["assd_mm"] = float(overlap.loc[method, "assd_mm"]) if method in overlap.index else float("nan")
        row["final_metric"] = float(r["final_metric"])
        row["iterations"] = int(r["iterations"])
        row["stop"] = r["stop"]
        row["runtime_s"] = float(r["runtime_s"])
        rows.append(row)
    return pd.DataFrame(rows)


def run_experiments(ctx: EvaluationContext, configs: list[ExperimentConfig]) -> pd.DataFrame:
    """Run several configurations; one row per (configuration, method)."""
    return pd.concat([run_experiment(ctx, cfg) for cfg in configs], ignore_index=True)
