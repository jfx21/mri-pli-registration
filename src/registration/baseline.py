"""Baseline 2D cross-modal registration (Rigid + Affine) in physical space using SimpleITK."""

from __future__ import annotations

from pathlib import Path

import SimpleITK as sitk


def _configure_base_registration(
    fixed_mask: sitk.Image | None = None,
    number_of_histogram_bins: int = 50,
    learning_rate: float = 1.0,
    min_step: float = 1e-4,
    number_of_iterations: int = 300,
    shrink_factors: tuple[int, ...] = (4, 2, 1),
    smoothing_sigmas_mm: tuple[float, ...] = (1.6, 0.8, 0.0),
) -> tuple[sitk.ImageRegistrationMethod, list[float]]:
    """Build a deterministic multi-resolution Mattes MI registration method and metric history list."""
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=number_of_histogram_bins)
    reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetInterpolator(sitk.sitkLinear)

    if fixed_mask is not None:
        reg.SetMetricFixedMask(sitk.Cast(fixed_mask, sitk.sitkUInt8))

    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=learning_rate,
        minStep=min_step,
        numberOfIterations=number_of_iterations,
        relaxationFactor=0.5,
        gradientMagnitudeTolerance=1e-6,
    )
    reg.SetOptimizerScalesFromPhysicalShift()

    reg.SetShrinkFactorsPerLevel(shrinkFactors=list(shrink_factors))
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=list(smoothing_sigmas_mm))
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    history: list[float] = []
    reg.AddCommand(sitk.sitkIterationEvent, lambda: history.append(float(reg.GetMetricValue())))
    return reg, history


def register_rigid(
    fixed: sitk.Image,
    moving: sitk.Image,
    fixed_mask: sitk.Image | None = None,
    number_of_histogram_bins: int = 50,
    learning_rate: float = 1.0,
    number_of_iterations: int = 300,
) -> tuple[sitk.Transform, list[float], str]:
    """Run 2D multi-resolution Rigid registration (Euler2DTransform) using Mattes MI."""
    fixed_f = sitk.Cast(fixed, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving, sitk.sitkFloat32)

    initial_tx = sitk.CenteredTransformInitializer(
        fixed_f,
        moving_f,
        sitk.Euler2DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    reg, history = _configure_base_registration(
        fixed_mask=fixed_mask,
        number_of_histogram_bins=number_of_histogram_bins,
        learning_rate=learning_rate,
        number_of_iterations=number_of_iterations,
    )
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
    number_of_histogram_bins: int = 50,
    learning_rate: float = 0.5,
    number_of_iterations: int = 300,
) -> tuple[sitk.Transform, list[float], str]:
    """Run 2D multi-resolution Affine registration initialized from a Rigid transform."""
    fixed_f = sitk.Cast(fixed, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving, sitk.sitkFloat32)

    initial_affine = rigid_to_affine_transform(initial_rigid)

    reg, history = _configure_base_registration(
        fixed_mask=fixed_mask,
        number_of_histogram_bins=number_of_histogram_bins,
        learning_rate=learning_rate,
        number_of_iterations=number_of_iterations,
        shrink_factors=(2, 1),
        smoothing_sigmas_mm=(0.8, 0.0),
    )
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

