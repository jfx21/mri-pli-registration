"""Contract update helpers for Task 4A/4B baseline and Task 5 deformable registration outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.preprocess.io_space import load_contract, to_relative_posix


def update_baseline_registration_contract(
    contract_path: Path,
    repo_root: Path,
    rigid_transform_path: Path,
    affine_transform_path: Path,
    poc_overlay_image_path: Path,
    subsampling_level: str = "low_mri_matched",
    metric: str = "MattesMutualInformation",
    registration_library: str = "SimpleITK",
    rigid_final_metric: float | None = None,
    affine_final_metric: float | None = None,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update registration_library and baseline_registration in metadata_contract.json.

    ``parameters`` is the full effective Rigid/Affine parameter set (see ``resolve_baseline_parameters``).
    """
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)

    contract["registration_library"] = registration_library
    baseline = contract.setdefault("baseline_registration", {})
    baseline["metric"] = metric
    baseline["subsampling_level"] = subsampling_level
    baseline["rigid_transform_path"] = to_relative_posix(rigid_transform_path, repo_root)
    baseline["affine_transform_path"] = to_relative_posix(affine_transform_path, repo_root)
    baseline["poc_overlay_image_path"] = to_relative_posix(poc_overlay_image_path, repo_root)

    if rigid_final_metric is not None:
        baseline["rigid_final_metric"] = round(float(rigid_final_metric), 6)
    if affine_final_metric is not None:
        baseline["affine_final_metric"] = round(float(affine_final_metric), 6)
    if parameters is not None:
        baseline["parameters"] = parameters

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract


def update_physical_audit_contract(
    contract_path: Path,
    repo_root: Path,
    audit_table_path: Path,
    passed: bool,
    n_checks: int,
) -> dict[str, Any]:
    """Record the Task 4B physical-space audit result in the baseline_registration block."""
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)

    baseline = contract.setdefault("baseline_registration", {})
    baseline["physical_audit_path"] = to_relative_posix(audit_table_path, repo_root)
    baseline["physical_audit_passed"] = bool(passed)
    baseline["physical_audit_n_checks"] = int(n_checks)

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract


def update_deformable_registration_contract(
    contract_path: Path,
    repo_root: Path,
    initial_transform_path: Path,
    bspline_transform_path: Path,
    syn_warp_path: Path,
    metrics_table_path: Path,
    figure_paths: dict[str, Path],
    parameters: dict[str, Any],
    deformation: dict[str, dict[str, float]],
    subsampling_level: str = "low_mri_matched",
) -> dict[str, Any]:
    """Record Task 5 outputs in the ``deformable_registration`` block of metadata_contract.json.

    ``deformation`` maps method name -> ``deformation_statistics`` summary (inside the MRI mask).
    """
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)

    block = contract.setdefault("deformable_registration", {})
    block["subsampling_level"] = subsampling_level
    block["initial_transform_path"] = to_relative_posix(initial_transform_path, repo_root)
    block["bspline_transform_path"] = to_relative_posix(bspline_transform_path, repo_root)
    block["syn_warp_path"] = to_relative_posix(syn_warp_path, repo_root)
    block["metrics_table_path"] = to_relative_posix(metrics_table_path, repo_root)
    block["figure_paths"] = {name: to_relative_posix(path, repo_root) for name, path in figure_paths.items()}
    block["deformation"] = {
        method: {key: round(float(value), 6) for key, value in stats.items()} for method, stats in deformation.items()
    }
    block["parameters"] = parameters

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract
