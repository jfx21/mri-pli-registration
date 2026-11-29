"""Task 5 deformable 2D registration of subsampled PLI to MRI, initialized from the Task 4A Affine transform.

* ``register_bspline`` - SimpleITK free-form B-Spline (Mattes MI, gradient descent with line search,
  multi-resolution mesh refinement)

The deformable stage is always estimated on top of the fixed Affine transform
(``SetMovingInitialTransform``), so the returned transform is a composite
``Affine o B-Spline`` that maps fixed MRI physical points to moving PLI physical points and can be
applied to any PLI resolution level (including full resolution) exactly like the baseline transforms.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk

from .baseline import _INTERPOLATORS, _SAMPLING_STRATEGIES, _merge_checked

# ---------------------------------------------------------------------------
# Deformable registration parameters
# ---------------------------------------------------------------------------
# Single source of truth for the Task 5 deformable hyperparameters, merged with overrides from
# ``validation_and_deformable.parameters`` in metadata_contract.json by ``resolve_deformable_parameters``.

DEFAULT_DEFORMABLE_PARAMETERS: dict[str, Any] = {
    "use_fixed_mask": True,
    "bspline": {
        "metric": "MattesMutualInformation",
        "number_of_histogram_bins": 50,
        "sampling_strategy": "NONE",  # NONE | RANDOM | REGULAR
        "sampling_percentage": 1.0,  # used only when sampling_strategy != NONE
        "sampling_seed": 42,  # used only when sampling_strategy != NONE
        "interpolator": "linear",  # linear | nearest | bspline
        "optimizer": "GradientDescentLineSearch",
        "optimizer_scales": "PhysicalShift",  # re-estimated at every level (mesh refinement changes #params)
        # Initial control-point spacing (mm) on the fixed MRI field of view; the mesh is refined per level by
        # ``mesh_scale_factors`` (1 = initial mesh, 2 = twice as many mesh cells per axis).
        "control_point_spacing_mm": 10.0,
        "spline_order": 3,
        "mesh_scale_factors": [1, 2],
        "shrink_factors": [2, 1],
        "smoothing_sigmas_mm": [0.8, 0.0],
        "learning_rate": 5.0,
        "number_of_iterations": 100,
        "convergence_minimum_value": 1e-4,
        "convergence_window_size": 5,
    },
}


def _validate_bspline(cfg: dict[str, Any]) -> None:
    expected = set(DEFAULT_DEFORMABLE_PARAMETERS["bspline"])
    if set(cfg) != expected:
        raise KeyError(
            f"bspline: parameter keys differ from defaults "
            f"(missing={sorted(expected - set(cfg))}, unknown={sorted(set(cfg) - expected)})."
        )
    n_levels = len(cfg["shrink_factors"])
    if not (len(cfg["smoothing_sigmas_mm"]) == len(cfg["mesh_scale_factors"]) == n_levels):
        raise ValueError("bspline: shrink_factors, smoothing_sigmas_mm and mesh_scale_factors must have the same length.")
    if cfg["metric"] != "MattesMutualInformation":
        raise ValueError("bspline: metric must be 'MattesMutualInformation'.")
    if cfg["optimizer"] != "GradientDescentLineSearch":
        raise ValueError("bspline: optimizer must be 'GradientDescentLineSearch'.")
    if cfg["optimizer_scales"] != "PhysicalShift":
        raise ValueError("bspline: optimizer_scales must be 'PhysicalShift'.")
    if cfg["sampling_strategy"] not in _SAMPLING_STRATEGIES:
        raise ValueError(f"bspline: sampling_strategy must be one of {sorted(_SAMPLING_STRATEGIES)}.")
    if cfg["interpolator"] not in _INTERPOLATORS:
        raise ValueError(f"bspline: interpolator must be one of {sorted(_INTERPOLATORS)}.")
    if not 0.0 < float(cfg["sampling_percentage"]) <= 1.0:
        raise ValueError("bspline: sampling_percentage must be in (0, 1].")
    if float(cfg["control_point_spacing_mm"]) <= 0.0:
        raise ValueError("bspline: control_point_spacing_mm must be > 0.")
    if int(cfg["spline_order"]) not in (1, 2, 3):
        raise ValueError("bspline: spline_order must be 1, 2 or 3.")
    if any(int(v) < 1 for v in cfg["mesh_scale_factors"]):
        raise ValueError("bspline: mesh_scale_factors must be >= 1.")


def resolve_deformable_parameters(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the full deformable parameter set: defaults deep-merged with validated overrides."""
    params = _merge_checked(DEFAULT_DEFORMABLE_PARAMETERS, overrides or {}, "")
    _validate_bspline(params["bspline"])
    return params


def bspline_mesh_size(fixed: sitk.Image, control_point_spacing_mm: float) -> list[int]:
    """Number of B-Spline mesh cells per axis so control points are ~``control_point_spacing_mm`` apart."""
    extent = [sz * sp for sz, sp in zip(fixed.GetSize(), fixed.GetSpacing())]
    return [max(1, int(round(e / float(control_point_spacing_mm)))) for e in extent]


def register_bspline(
    fixed: sitk.Image,
    moving: sitk.Image,
    initial_transform: sitk.Transform,
    fixed_mask: sitk.Image | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[sitk.CompositeTransform, list[float], str]:
    """Run 2D multi-resolution B-Spline registration on top of a fixed (Affine) initial transform.

    ``params`` is ``resolve_deformable_parameters(...)["bspline"]`` (defaults when None).
    Returns ``(composite, metric_history, stop_condition)`` where ``composite`` applies the B-Spline
    first and then ``initial_transform`` (fixed MRI point -> moving PLI point).
    """
    cfg = params if params is not None else resolve_deformable_parameters()["bspline"]
    _validate_bspline(cfg)
    fixed_f = sitk.Cast(fixed, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving, sitk.sitkFloat32)

    mesh = bspline_mesh_size(fixed_f, cfg["control_point_spacing_mm"])
    bspline_init = sitk.BSplineTransformInitializer(fixed_f, mesh, order=int(cfg["spline_order"]))

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=int(cfg["number_of_histogram_bins"]))
    reg.SetMetricSamplingStrategy(_SAMPLING_STRATEGIES[cfg["sampling_strategy"]])
    if cfg["sampling_strategy"] != "NONE":
        reg.SetMetricSamplingPercentage(float(cfg["sampling_percentage"]), int(cfg["sampling_seed"]))
    reg.SetInterpolator(_INTERPOLATORS[cfg["interpolator"]])
    if fixed_mask is not None:
        reg.SetMetricFixedMask(sitk.Cast(fixed_mask, sitk.sitkUInt8))

    reg.SetOptimizerAsGradientDescentLineSearch(
        learningRate=float(cfg["learning_rate"]),
        numberOfIterations=int(cfg["number_of_iterations"]),
        convergenceMinimumValue=float(cfg["convergence_minimum_value"]),
        convergenceWindowSize=int(cfg["convergence_window_size"]),
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(shrinkFactors=[int(v) for v in cfg["shrink_factors"]])
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[float(v) for v in cfg["smoothing_sigmas_mm"]])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    reg.SetMovingInitialTransform(initial_transform)
    reg.SetInitialTransformAsBSpline(
        bspline_init,
        inPlace=True,
        scaleFactors=[int(v) for v in cfg["mesh_scale_factors"]],
    )

    history: list[float] = []
    reg.AddCommand(sitk.sitkIterationEvent, lambda: history.append(float(reg.GetMetricValue())))

    reg.Execute(fixed_f, moving_f)
    stop_condition = reg.GetOptimizerStopConditionDescription()

    composite = sitk.CompositeTransform(2)
    composite.AddTransform(initial_transform)
    composite.AddTransform(bspline_init)  # applied first (ITK composite: last added is applied first)
    return composite, history, stop_condition


def transform_to_displacement(transform: sitk.Transform, reference: sitk.Image) -> sitk.Image:
    """Dense displacement field (mm, vector float64) of ``transform`` sampled on the ``reference`` grid."""
    return sitk.TransformToDisplacementField(
        transform,
        sitk.sitkVectorFloat64,
        reference.GetSize(),
        reference.GetOrigin(),
        reference.GetSpacing(),
        reference.GetDirection(),
    )


def deformation_statistics(
    deformable: sitk.Transform,
    reference: sitk.Image,
    linear: sitk.Transform | None = None,
    mask: sitk.Image | None = None,
) -> dict[str, float]:
    """Topology / magnitude summary of a deformable transform on the fixed grid.

    If ``linear`` is given, the residual (non-linear) displacement is ``deformable(x) - linear(x)``, i.e. how
    far the deformable result moves each point beyond the Affine baseline. Jacobian determinants are of the
    full mapping; their ratio to ``det(linear)`` isolates the local area change of the non-linear part.
    A determinant ``<= 0`` means folding (topology violation).
    """
    field = transform_to_displacement(deformable, reference)
    jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
    disp = sitk.GetArrayFromImage(field)

    linear_det = 1.0
    if linear is not None:
        lin_field = transform_to_displacement(linear, reference)
        disp = disp - sitk.GetArrayFromImage(lin_field)
        linear_det = float(np.median(sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(lin_field))))

    keep = np.ones(jac.shape, dtype=bool) if mask is None else sitk.GetArrayFromImage(mask) > 0
    jac_rel = jac[keep] / linear_det
    mag = np.linalg.norm(disp[keep], axis=-1)
    return {
        "jacobian_min": float(jac_rel.min()),
        "jacobian_max": float(jac_rel.max()),
        "jacobian_mean": float(jac_rel.mean()),
        "folding_fraction": float(np.mean(jac[keep] <= 0.0)),
        "residual_displacement_mean_mm": float(mag.mean()),
        "residual_displacement_max_mm": float(mag.max()),
    }
