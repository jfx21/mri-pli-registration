"""Task 4 baseline registration package (Rigid + Affine in SimpleITK)."""

from .baseline import (
    DEFAULT_BASELINE_PARAMETERS,
    resolve_baseline_parameters,
    load_transform,
    register_affine,
    register_rigid,
    resample_fixed_to_moving,
    resample_moving_to_fixed,
    rigid_to_affine_transform,
    save_transform,
    get_affine_parameters
)
from .audit import (
    audit_contract_images,
    audit_fullres_mapping,
    audit_to_frame,
    audit_transform,
    save_audit_table,
)
from .contract import update_baseline_registration_contract, update_physical_audit_contract
from .qc import plot_metric_history, save_poc_overlay_figure

__all__ = [
    "DEFAULT_BASELINE_PARAMETERS",
    "resolve_baseline_parameters",
    "audit_contract_images",
    "audit_fullres_mapping",
    "audit_to_frame",
    "audit_transform",
    "save_audit_table",
    "load_transform",
    "plot_metric_history",
    "register_affine",
    "register_rigid",
    "resample_fixed_to_moving",
    "resample_moving_to_fixed",
    "rigid_to_affine_transform",
    "save_poc_overlay_figure",
    "save_transform",
    "update_baseline_registration_contract",
    "update_physical_audit_contract",
]
