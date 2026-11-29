"""Registration package: Tasks 4A/4B baseline (Rigid + Affine in SimpleITK, physical-space audit), Task 5 metrics and deformable registration."""

from .audit import (
    audit_contract_images,
    audit_fullres_mapping,
    audit_to_frame,
    audit_transform,
    save_audit_table,
)
from .baseline import (
    DEFAULT_BASELINE_PARAMETERS,
    extract_affine_2d,
    extract_euler_2d,
    get_affine_parameters,
    load_transform,
    register_affine,
    register_rigid,
    resample_fixed_to_moving,
    resample_moving_to_fixed,
    resolve_baseline_parameters,
    rigid_to_affine_transform,
    save_transform,
)
from .contract import update_baseline_registration_contract, update_physical_audit_contract
from .deformable import (
    DEFAULT_DEFORMABLE_PARAMETERS,
    bspline_mesh_size,
    deformation_statistics,
    register_bspline,
    resolve_deformable_parameters,
    transform_to_displacement,
)
from .metrics import (
    compare_alignments,
    evaluate_alignment,
    mattes_mutual_information,
    mutual_information,
    normalized_cross_correlation,
    normalized_mutual_information,
)
from .qc import plot_metric_history, save_poc_overlay_figure

__all__ = [
    "DEFAULT_BASELINE_PARAMETERS",
    "DEFAULT_DEFORMABLE_PARAMETERS",
    "audit_contract_images",
    "audit_fullres_mapping",
    "audit_to_frame",
    "audit_transform",
    "bspline_mesh_size",
    "compare_alignments",
    "deformation_statistics",
    "evaluate_alignment",
    "extract_affine_2d",
    "extract_euler_2d",
    "get_affine_parameters",
    "load_transform",
    "mattes_mutual_information",
    "mutual_information",
    "normalized_cross_correlation",
    "normalized_mutual_information",
    "plot_metric_history",
    "register_affine",
    "register_bspline",
    "register_rigid",
    "resample_fixed_to_moving",
    "resample_moving_to_fixed",
    "resolve_baseline_parameters",
    "resolve_deformable_parameters",
    "rigid_to_affine_transform",
    "save_audit_table",
    "save_poc_overlay_figure",
    "save_transform",
    "transform_to_displacement",
    "update_baseline_registration_contract",
    "update_physical_audit_contract",
]
