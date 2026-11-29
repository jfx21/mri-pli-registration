"""Contract update helper for Task 4A baseline registration outputs."""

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
) -> dict[str, Any]:
    """Update registration_library and baseline_registration in metadata_contract.json."""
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

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract
