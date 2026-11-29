"""Baseline 2D cross-modal registration (Rigid + Affine) in physical space using SimpleITK."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import SimpleITK as sitk

# ---------------------------------------------------------------------------
# Registration parameters
# ---------------------------------------------------------------------------
# Single source of truth for every Rigid / Affine hyperparameter. Defaults reproduce the Task 4A baseline.
# Overrides (from metadata_contract.json or Task 7 sensitivity runs) are merged on top with
# ``resolve_baseline_parameters`` and the effective set is written back to the contract.

_STAGE_COMMON: dict[str, Any] = {
    "metric": "MattesMutualInformation",
    "number_of_histogram_bins": 50,
    "sampling_strategy": "NONE",  # NONE | RANDOM | REGULAR
    "sampling_percentage": 1.0,  # used only when sampling_strategy != NONE
    "sampling_seed": 42,  # used only when sampling_strategy != NONE
    "interpolator": "linear",  # linear | nearest | bspline
    "optimizer": "RegularStepGradientDescent",
    "optimizer_scales": "PhysicalShift",
    "min_step": 1e-4,
    "relaxation_factor": 0.5,
    "gradient_magnitude_tolerance": 1e-6,
}

DEFAULT_BASELINE_PARAMETERS: dict[str, Any] = {
    "use_fixed_mask": True,
    "rigid": {
        **_STAGE_COMMON,
        "initializer": "GEOMETRY",  # GEOMETRY | MOMENTS
        "learning_rate": 1.0,
        "number_of_iterations": 300,
        "shrink_factors": [4, 2, 1],
        "smoothing_sigmas_mm": [1.6, 0.8, 0.0],
    },
    "affine": {
        **_STAGE_COMMON,
        "learning_rate": 0.5,
        "number_of_iterations": 300,
        "shrink_factors": [2, 1],
        "smoothing_sigmas_mm": [0.8, 0.0],
    },
}

_SAMPLING_STRATEGIES = {
    "NONE": sitk.ImageRegistrationMethod.NONE,
    "RANDOM": sitk.ImageRegistrationMethod.RANDOM,
    "REGULAR": sitk.ImageRegistrationMethod.REGULAR,
}
_INTERPOLATORS = {"linear": sitk.sitkLinear, "nearest": sitk.sitkNearestNeighbor, "bspline": sitk.sitkBSpline}
_INITIALIZERS = {
    "GEOMETRY": sitk.CenteredTransformInitializerFilter.GEOMETRY,
    "MOMENTS": sitk.CenteredTransformInitializerFilter.MOMENTS,
}
# Similarity metrics available to every SimpleITK stage (default: MattesMutualInformation). The two MI variants are
# cross-modal; Correlation assumes a linear intensity relation (mono-modal reference); ANTSNeighborhoodCorrelation is
# a local correlation (radius ANTS_NEIGHBORHOOD_RADIUS voxels) that tolerates slowly varying intensity relations.
SIMILARITY_METRICS = (
    "MattesMutualInformation",
    "JointHistogramMutualInformation",
    "Correlation",
    "ANTSNeighborhoodCorrelation",
)
ANTS_NEIGHBORHOOD_RADIUS = 2
JOINT_HISTOGRAM_SMOOTHING_VARIANCE = 1.5

# Recorded for provenance; the baseline implements only these choices.
_FIXED_CHOICES = {
    "metric": set(SIMILARITY_METRICS),
    "optimizer": {"RegularStepGradientDescent"},
    "optimizer_scales": {"PhysicalShift"},
}


def _merge_checked(base: dict[str, Any], overrides: dict[str, Any], path: str) -> dict[str, Any]:
    """Deep-merge overrides into base, rejecting unknown keys (catches typos in contract / sweeps)."""
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if key not in base:
            raise KeyError(f"Unknown registration parameter '{path}{key}'. Allowed: {sorted(base)}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"Registration parameter '{path}{key}' must be a mapping.")
            merged[key] = _merge_checked(base[key], value, f"{path}{key}.")
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _validate_stage(stage: str, cfg: dict[str, Any]) -> None:
    """Validate one stage config ('rigid' or 'affine')."""
    expected_keys = set(DEFAULT_BASELINE_PARAMETERS[stage])
    if set(cfg) != expected_keys:
        raise KeyError(
            f"{stage}: parameter keys differ from defaults "
            f"(missing={sorted(expected_keys - set(cfg))}, unknown={sorted(set(cfg) - expected_keys)})."
        )
    if len(cfg["shrink_factors"]) != len(cfg["smoothing_sigmas_mm"]):
        raise ValueError(f"{stage}: shrink_factors and smoothing_sigmas_mm must have the same length.")
    if cfg["sampling_strategy"] not in _SAMPLING_STRATEGIES:
        raise ValueError(f"{stage}: sampling_strategy must be one of {sorted(_SAMPLING_STRATEGIES)}.")
    if cfg["interpolator"] not in _INTERPOLATORS:
        raise ValueError(f"{stage}: interpolator must be one of {sorted(_INTERPOLATORS)}.")
    if "initializer" in cfg and cfg["initializer"] not in _INITIALIZERS:
        raise ValueError(f"{stage}: initializer must be one of {sorted(_INITIALIZERS)}.")
    for key, allowed in _FIXED_CHOICES.items():
        if cfg[key] not in allowed:
            raise ValueError(f"{stage}: {key} must be one of {sorted(allowed)} (baseline supports only these).")
    if not 0.0 < float(cfg["sampling_percentage"]) <= 1.0:
        raise ValueError(f"{stage}: sampling_percentage must be in (0, 1].")


def resolve_baseline_parameters(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the full Rigid/Affine parameter set: defaults deep-merged with validated overrides."""
    params = _merge_checked(DEFAULT_BASELINE_PARAMETERS, overrides or {}, "")
    for stage in ("rigid", "affine"):
        _validate_stage(stage, params[stage])
    return params


def set_similarity_metric(reg: sitk.ImageRegistrationMethod, cfg: dict[str, Any]) -> None:
    """Set the stage's similarity metric (``cfg["metric"]``; histogram bins apply to the MI metrics only)."""
    metric = cfg["metric"]
    if metric == "MattesMutualInformation":
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=int(cfg["number_of_histogram_bins"]))
    elif metric == "JointHistogramMutualInformation":
        reg.SetMetricAsJointHistogramMutualInformation(
            numberOfHistogramBins=int(cfg["number_of_histogram_bins"]),
            varianceForJointPDFSmoothing=JOINT_HISTOGRAM_SMOOTHING_VARIANCE,
        )
    elif metric == "Correlation":
        reg.SetMetricAsCorrelation()
    elif metric == "ANTSNeighborhoodCorrelation":
        reg.SetMetricAsANTSNeighborhoodCorrelation(radius=ANTS_NEIGHBORHOOD_RADIUS)
    else:
        raise ValueError(f"metric must be one of {list(SIMILARITY_METRICS)}.")


def _configure_base_registration(
    cfg: dict[str, Any],
    fixed_mask: sitk.Image | None = None,
) -> tuple[sitk.ImageRegistrationMethod, list[float]]:
    """Build a multi-resolution Mattes MI registration method from one stage config, plus a metric history list."""
    reg = sitk.ImageRegistrationMethod()
    set_similarity_metric(reg, cfg)
    reg.SetMetricSamplingStrategy(_SAMPLING_STRATEGIES[cfg["sampling_strategy"]])
    if cfg["sampling_strategy"] != "NONE":
        reg.SetMetricSamplingPercentage(float(cfg["sampling_percentage"]), int(cfg["sampling_seed"]))
    reg.SetInterpolator(_INTERPOLATORS[cfg["interpolator"]])

    if fixed_mask is not None:
        reg.SetMetricFixedMask(sitk.Cast(fixed_mask, sitk.sitkUInt8))

    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=float(cfg["learning_rate"]),
        minStep=float(cfg["min_step"]),
        numberOfIterations=int(cfg["number_of_iterations"]),
        relaxationFactor=float(cfg["relaxation_factor"]),
        gradientMagnitudeTolerance=float(cfg["gradient_magnitude_tolerance"]),
    )
    reg.SetOptimizerScalesFromPhysicalShift()

    reg.SetShrinkFactorsPerLevel(shrinkFactors=[int(v) for v in cfg["shrink_factors"]])
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[float(v) for v in cfg["smoothing_sigmas_mm"]])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    history: list[float] = []
    reg.AddCommand(sitk.sitkIterationEvent, lambda: history.append(float(reg.GetMetricValue())))
    return reg, history


def initial_rigid_transform(fixed: sitk.Image, moving: sitk.Image, params: dict[str, Any] | None = None) -> sitk.Euler2DTransform:
    """The centered Euler2D start pose used by ``register_rigid`` (initializer from the stage config)."""
    cfg = params if params is not None else resolve_baseline_parameters()["rigid"]
    tx = sitk.CenteredTransformInitializer(
        sitk.Cast(fixed, sitk.sitkFloat32),
        sitk.Cast(moving, sitk.sitkFloat32),
        sitk.Euler2DTransform(),
        _INITIALIZERS[cfg["initializer"]],
    )
    return sitk.Euler2DTransform(tx)


def register_rigid(
    fixed: sitk.Image,
    moving: sitk.Image,
    fixed_mask: sitk.Image | None = None,
    params: dict[str, Any] | None = None,
    initial_transform: sitk.Euler2DTransform | None = None,
) -> tuple[sitk.Transform, list[float], str]:
    """Run 2D multi-resolution Rigid registration (Euler2DTransform) using Mattes MI.

    ``params`` is the stage config ``resolve_baseline_parameters(...)["rigid"]`` (defaults when None).
    ``initial_transform`` replaces the centered initializer (used by Task 7 to start from a perturbed pose).
    """
    cfg = params if params is not None else resolve_baseline_parameters()["rigid"]
    _validate_stage("rigid", cfg)
    fixed_f = sitk.Cast(fixed, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving, sitk.sitkFloat32)

    initial_tx = (
        initial_rigid_transform(fixed_f, moving_f, cfg) if initial_transform is None else sitk.Euler2DTransform(initial_transform)
    )

    reg, history = _configure_base_registration(cfg, fixed_mask=fixed_mask)
    reg.SetInitialTransform(initial_tx, inPlace=False)

    final_tx = reg.Execute(fixed_f, moving_f)
    stop_condition = reg.GetOptimizerStopConditionDescription()
    return final_tx, history, stop_condition


def rigid_to_affine_transform(rigid_tx: sitk.Transform) -> sitk.AffineTransform:
    """Convert an Euler2DTransform (or CompositeTransform containing one) into a 2D AffineTransform."""
    euler = extract_euler_2d(rigid_tx)
    affine = sitk.AffineTransform(2)
    affine.SetCenter(euler.GetCenter())
    affine.SetMatrix(euler.GetMatrix())
    affine.SetTranslation(euler.GetTranslation())
    return affine


def register_affine(
    fixed: sitk.Image,
    moving: sitk.Image,
    initial_rigid: sitk.Transform,
    fixed_mask: sitk.Image | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[sitk.Transform, list[float], str]:
    """Run 2D multi-resolution Affine registration initialized from a Rigid transform.

    ``params`` is the stage config ``resolve_baseline_parameters(...)["affine"]`` (defaults when None).
    """
    cfg = params if params is not None else resolve_baseline_parameters()["affine"]
    _validate_stage("affine", cfg)
    fixed_f = sitk.Cast(fixed, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving, sitk.sitkFloat32)

    initial_affine = rigid_to_affine_transform(initial_rigid)

    reg, history = _configure_base_registration(cfg, fixed_mask=fixed_mask)
    reg.SetInitialTransform(initial_affine, inPlace=False)

    final_tx = reg.Execute(fixed_f, moving_f)
    stop_condition = reg.GetOptimizerStopConditionDescription()
    return final_tx, history, stop_condition


def resample_moving_to_fixed(
    moving: sitk.Image,
    fixed: sitk.Image,
    transform: sitk.Transform,
    interpolator: int = sitk.sitkLinear,
    default_value: float = 0.0,
) -> sitk.Image:
    """Resample moving image (subsampled or full-res PLI) onto the fixed MRI physical grid."""
    return sitk.Resample(
        sitk.Cast(moving, sitk.sitkFloat32),
        fixed,
        transform,
        interpolator,
        default_value,
        sitk.sitkFloat32,
    )


def resample_fixed_to_moving(
    fixed: sitk.Image,
    moving: sitk.Image,
    transform: sitk.Transform,
    interpolator: int = sitk.sitkLinear,
    default_value: float = 0.0,
) -> sitk.Image:
    """Warp fixed MRI onto the moving PLI physical grid using the inverse transform."""
    return sitk.Resample(
        sitk.Cast(fixed, sitk.sitkFloat32),
        moving,
        transform.GetInverse(),
        interpolator,
        default_value,
        sitk.sitkFloat32,
    )


def save_transform(transform: sitk.Transform, output_path: Path) -> Path:
    """Save a SimpleITK transform (.tfm) to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteTransform(transform, str(output_path))
    return output_path


def load_transform(transform_path: Path) -> sitk.Transform:
    """Load a SimpleITK transform (.tfm) from disk."""
    return sitk.ReadTransform(str(transform_path))

def extract_euler_2d(transform: sitk.Transform) -> sitk.Euler2DTransform:
    """Extract a concrete Euler2DTransform from a SimpleITK Transform or CompositeTransform."""
    tx = transform
    if isinstance(tx, sitk.CompositeTransform) and tx.GetNumberOfTransforms() > 0:
        tx = tx.GetNthTransform(tx.GetNumberOfTransforms() - 1)
    if isinstance(tx, sitk.Euler2DTransform):
        return tx
    try:
        downcast = tx.Downcast()
        if isinstance(downcast, sitk.Euler2DTransform):
            return downcast
    except Exception:
        pass

    euler = sitk.Euler2DTransform()
    params = tx.GetParameters()
    if len(params) == euler.GetNumberOfParameters():
        euler.SetParameters(params)
    fixed_params = tx.GetFixedParameters()
    if len(fixed_params) == euler.GetNumberOfFixedParameters():
        euler.SetFixedParameters(fixed_params)
    return euler

def extract_affine_2d(transform: sitk.Transform) -> sitk.AffineTransform:
    """Extract or reconstruct a 2D AffineTransform from a SimpleITK Transform."""
    tx = transform
    if isinstance(tx, sitk.CompositeTransform) and tx.GetNumberOfTransforms() > 0:
        tx = tx.GetNthTransform(tx.GetNumberOfTransforms() - 1)
    if isinstance(tx, sitk.AffineTransform):
        return tx
    try:
        downcast = tx.Downcast()
        if isinstance(downcast, sitk.AffineTransform):
            return downcast
    except Exception:
        pass

    affine = sitk.AffineTransform(2)
    params = list(tx.GetParameters())
    if len(params) == affine.GetNumberOfParameters():
        affine.SetParameters(params)
    fixed_params = list(tx.GetFixedParameters())
    if len(fixed_params) == affine.GetNumberOfFixedParameters():
        affine.SetFixedParameters(fixed_params)
    return affine

def get_affine_parameters(transform: sitk.Transform) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return (matrix, translation) from an AffineTransform or CompositeTransform."""
    tx = transform
    if isinstance(tx, sitk.CompositeTransform) and tx.GetNumberOfTransforms() > 0:
        tx = tx.GetNthTransform(tx.GetNumberOfTransforms() - 1)
    try:
        aff = sitk.AffineTransform(tx)
        return aff.GetMatrix(), aff.GetTranslation()
    except Exception:
        try:
            downcast = tx.Downcast()
            return downcast.GetMatrix(), downcast.GetTranslation()
        except Exception:
            params = list(tx.GetParameters())
            # 2D Affine has 6 parameters: 4 matrix entries + 2 translation entries
            if len(params) >= 6:
                return tuple(params[:4]), tuple(params[4:6])
            raise AttributeError(f"Cannot extract matrix/translation from transform type {type(transform)}")

