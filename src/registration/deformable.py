"""Task 5 deformable 2D registration of subsampled PLI to MRI, initialized from the Task 4A Affine transform.

* ``register_bspline`` - SimpleITK free-form B-Spline (Mattes MI, gradient descent with line search,
  multi-resolution mesh refinement)
* ``register_syn``     - ANTsPy symmetric diffeomorphic SyN (``SyNOnly``, Mattes MI); the ANTs displacement
  field is converted to a SimpleITK ``DisplacementFieldTransform`` so both methods share one transform API

The deformable stage is always estimated on top of the fixed Affine transform
(``SetMovingInitialTransform``), so the returned transform is a composite
``Affine o B-Spline`` that maps fixed MRI physical points to moving PLI physical points and can be
applied to any PLI resolution level (including full resolution) exactly like the baseline transforms.
``warp_to_fixed_space`` does that for full-resolution PLI, on the MRI grid or on a finer grid covering the same
MRI field of view.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import ants
import numpy as np
import SimpleITK as sitk

from .baseline import _INTERPOLATORS, _SAMPLING_STRATEGIES, _merge_checked

# ---------------------------------------------------------------------------
# Deformable registration parameters
# ---------------------------------------------------------------------------
# Single source of truth for the Task 5 deformable hyperparameters, merged with overrides from
# ``deformable_registration.parameters`` in metadata_contract.json by ``resolve_deformable_parameters``.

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
    "syn": {
        "type_of_transform": "SyNOnly",  # deformable stage only; the Affine baseline is the initial transform
        "syn_metric": "mattes",
        "syn_sampling": 32,  # number of histogram bins for Mattes MI
        "grad_step": 0.2,
        "flow_sigma": 3.0,  # update-field smoothing (voxels)
        "total_sigma": 0.0,  # total-field smoothing (voxels)
        "reg_iterations": [40, 20, 10],  # one entry per level (coarse -> full resolution)
        "random_seed": 42,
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


def _validate_syn(cfg: dict[str, Any]) -> None:
    expected = set(DEFAULT_DEFORMABLE_PARAMETERS["syn"])
    if set(cfg) != expected:
        raise KeyError(
            f"syn: parameter keys differ from defaults "
            f"(missing={sorted(expected - set(cfg))}, unknown={sorted(set(cfg) - expected)})."
        )
    if cfg["type_of_transform"] != "SyNOnly":
        raise ValueError("syn: type_of_transform must be 'SyNOnly' (the linear part comes from the Affine baseline).")
    if cfg["syn_metric"] not in ("mattes", "CC", "meansquares", "demons"):
        raise ValueError("syn: syn_metric must be one of ['CC', 'demons', 'mattes', 'meansquares'].")
    if not cfg["reg_iterations"] or any(int(v) < 0 for v in cfg["reg_iterations"]):
        raise ValueError("syn: reg_iterations must be a non-empty list of non-negative integers.")
    if float(cfg["grad_step"]) <= 0.0:
        raise ValueError("syn: grad_step must be > 0.")
    if float(cfg["flow_sigma"]) < 0.0 or float(cfg["total_sigma"]) < 0.0:
        raise ValueError("syn: flow_sigma and total_sigma must be >= 0.")


def resolve_deformable_parameters(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the full deformable parameter set: defaults deep-merged with validated overrides."""
    params = _merge_checked(DEFAULT_DEFORMABLE_PARAMETERS, overrides or {}, "")
    _validate_bspline(params["bspline"])
    _validate_syn(params["syn"])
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


def sitk_to_ants(img: sitk.Image) -> ants.ANTsImage:
    """Convert a 2D SimpleITK image to ANTsPy with identical physical geometry (origin, spacing, direction)."""
    arr = sitk.GetArrayFromImage(sitk.Cast(img, sitk.sitkFloat32)).T.copy()  # sitk [y, x] -> ants [x, y]
    dim = img.GetDimension()
    return ants.from_numpy(
        arr,
        origin=list(img.GetOrigin()),
        spacing=list(img.GetSpacing()),
        direction=np.array(img.GetDirection()).reshape(dim, dim),
    )


def _unwrap_single_composite(transform: sitk.Transform) -> sitk.Transform:
    """Return the inner transform of a one-element CompositeTransform (as returned by ``register_affine``).

    ANTs cannot read a CompositeTransform from a ``.mat`` file, so the Affine must be passed as a plain transform.
    """
    tx = transform
    while isinstance(tx, sitk.CompositeTransform) and tx.GetNumberOfTransforms() == 1:
        tx = tx.GetNthTransform(0).Downcast()
    if isinstance(tx, sitk.CompositeTransform):
        raise ValueError("register_syn needs a single linear initial transform, got a multi-transform composite.")
    return tx


def register_syn(
    fixed: sitk.Image,
    moving: sitk.Image,
    initial_transform: sitk.Transform,
    fixed_mask: sitk.Image | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[sitk.CompositeTransform, sitk.Image]:
    """Run ANTsPy SyN on top of a fixed (Affine) initial transform.

    ``params`` is ``resolve_deformable_parameters(...)["syn"]`` (defaults when None).
    Returns ``(composite, displacement_field)``: ``composite`` applies the SyN displacement field first and then
    ``initial_transform`` (fixed MRI point -> moving PLI point); ``displacement_field`` is the forward SyN warp
    (vector image on the fixed grid, mm) for saving as ``.nii.gz``.
    """
    cfg = params if params is not None else resolve_deformable_parameters()["syn"]
    _validate_syn(cfg)
    initial_transform = _unwrap_single_composite(initial_transform)

    with tempfile.TemporaryDirectory(prefix="ants_syn_") as tmp:
        tmp_dir = Path(tmp)
        init_path = tmp_dir / "initial_affine.mat"
        sitk.WriteTransform(initial_transform, str(init_path))
        result = ants.registration(
            fixed=sitk_to_ants(fixed),
            moving=sitk_to_ants(moving),
            type_of_transform=cfg["type_of_transform"],
            initial_transform=[str(init_path)],
            mask=sitk_to_ants(fixed_mask) if fixed_mask is not None else None,
            grad_step=float(cfg["grad_step"]),
            flow_sigma=float(cfg["flow_sigma"]),
            total_sigma=float(cfg["total_sigma"]),
            syn_metric=cfg["syn_metric"],
            syn_sampling=int(cfg["syn_sampling"]),
            reg_iterations=tuple(int(v) for v in cfg["reg_iterations"]),
            random_seed=int(cfg["random_seed"]),
            outprefix=str(tmp_dir / "syn_"),
            verbose=False,
        )
        warp_files = [f for f in result["fwdtransforms"] if f.endswith("Warp.nii.gz")]
        if len(warp_files) != 1:
            raise RuntimeError(f"Expected exactly one forward SyN warp, got {result['fwdtransforms']}.")
        field = sitk.ReadImage(warp_files[0], sitk.sitkVectorFloat64)

    composite = sitk.CompositeTransform(2)
    composite.AddTransform(initial_transform)
    # DisplacementFieldTransform takes ownership of (and empties) its input image, so pass a copy.
    composite.AddTransform(sitk.DisplacementFieldTransform(sitk.Image(field)))  # applied first
    return composite, field


def fixed_space_grid(fixed: sitk.Image, spacing_mm: float) -> sitk.Image:
    """Empty float image covering the same physical field of view and center as ``fixed`` at ``spacing_mm``."""
    old_size, old_sp, origin = fixed.GetSize(), fixed.GetSpacing(), fixed.GetOrigin()
    new_sp = [float(spacing_mm)] * fixed.GetDimension()
    new_size = [max(1, int(round(sz * sp / nsp))) for sz, sp, nsp in zip(old_size, old_sp, new_sp)]
    center = [o + 0.5 * (sz - 1) * sp for o, sz, sp in zip(origin, old_size, old_sp)]
    grid = sitk.Image(new_size, sitk.sitkFloat32)
    grid.SetSpacing(new_sp)
    grid.SetOrigin([c - 0.5 * (sz - 1) * nsp for c, sz, nsp in zip(center, new_size, new_sp)])
    grid.SetDirection(fixed.GetDirection())
    return grid


def warp_to_fixed_space(
    moving: sitk.Image,
    fixed: sitk.Image,
    transform: sitk.Transform,
    spacing_mm: float | None = None,
    anti_alias: bool = True,
    sigma_factor: float = 0.5,
) -> sitk.Image:
    """Resample a (full-resolution) PLI image into MRI space with any transform (linear, B-Spline or SyN).

    The output grid is the MRI grid (``spacing_mm=None``) or a finer grid over the same MRI field of view.
    When the output spacing is coarser than the input, the input is low-pass filtered first with the same
    anti-aliasing rule as the subsampling pyramid (``sigma = sigma_factor * sqrt(out_sp^2 - in_sp^2)``).
    """
    reference = fixed if spacing_mm is None else fixed_space_grid(fixed, spacing_mm)
    working = sitk.Cast(moving, sitk.sitkFloat32)
    if anti_alias:
        sigmas = [
            sigma_factor * math.sqrt(max(0.0, out_sp**2 - in_sp**2))
            for out_sp, in_sp in zip(reference.GetSpacing(), moving.GetSpacing())
        ]
        if max(sigmas) > 0.0:
            working = sitk.SmoothingRecursiveGaussian(working, sigmas)
    return sitk.Resample(working, reference, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)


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


def deformation_maps(
    deformable: sitk.Transform,
    reference: sitk.Image,
    linear: sitk.Transform | None = None,
) -> dict[str, np.ndarray]:
    """Per-pixel maps (``[y, x]`` arrays) of a deformable transform on the ``reference`` grid.

    * ``residual_displacement`` - ``deformable(x) - linear(x)`` in mm (``[y, x, 2]``); how far the deformable result
      moves each point beyond the linear baseline (full displacement when ``linear`` is None)
    * ``residual_magnitude_mm`` - its Euclidean norm
    * ``jacobian`` - Jacobian determinant of the full mapping (``<= 0`` means folding)
    * ``jacobian_relative`` - ``jacobian / det(linear)``: local area change of the non-linear part only
    """
    field = transform_to_displacement(deformable, reference)
    jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
    disp = sitk.GetArrayFromImage(field)

    linear_det = 1.0
    if linear is not None:
        lin_field = transform_to_displacement(linear, reference)
        disp = disp - sitk.GetArrayFromImage(lin_field)
        linear_det = float(np.median(sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(lin_field))))

    return {
        "residual_displacement": disp,
        "residual_magnitude_mm": np.linalg.norm(disp, axis=-1),
        "jacobian": jac,
        "jacobian_relative": jac / linear_det,
    }


def deformation_statistics(
    deformable: sitk.Transform,
    reference: sitk.Image,
    linear: sitk.Transform | None = None,
    mask: sitk.Image | None = None,
) -> dict[str, float]:
    """Topology / magnitude summary of ``deformation_maps`` inside ``mask`` (whole grid when None)."""
    maps = deformation_maps(deformable, reference, linear)
    jac = maps["jacobian"]
    keep = np.ones(jac.shape, dtype=bool) if mask is None else sitk.GetArrayFromImage(mask) > 0
    jac_rel = maps["jacobian_relative"][keep]
    mag = maps["residual_magnitude_mm"][keep]
    return {
        "jacobian_min": float(jac_rel.min()),
        "jacobian_max": float(jac_rel.max()),
        "jacobian_mean": float(jac_rel.mean()),
        "folding_fraction": float(np.mean(jac[keep] <= 0.0)),
        "residual_displacement_mean_mm": float(mag.mean()),
        "residual_displacement_max_mm": float(mag.max()),
    }


def save_displacement_field(field: sitk.Image, output_path: Path) -> Path:
    """Save a SyN displacement field (vector float64, mm) as ``.nii.gz`` (ANTs-compatible warp)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk.Cast(field, sitk.sitkVectorFloat64), str(output_path))
    return output_path


def load_syn_transform(initial_transform_path: Path, warp_path: Path) -> sitk.CompositeTransform:
    """Rebuild the SyN composite (warp applied first, then the Affine ``.tfm``) from saved files."""
    composite = sitk.CompositeTransform(2)
    composite.AddTransform(sitk.ReadTransform(str(initial_transform_path)))
    field = sitk.ReadImage(str(warp_path), sitk.sitkVectorFloat64)
    composite.AddTransform(sitk.DisplacementFieldTransform(field))
    return composite
