"""Contract update helper for Task 6 validation outputs (``validation_and_deformable`` block)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.preprocess.io_space import load_contract, to_relative_posix


def update_validation_contract(
    contract_path: Path,
    repo_root: Path,
    landmarks_mri_path: Path,
    landmarks_pli_path: Path,
    summary_csv_path: Path,
    tre_table_path: Path,
    overlap_table_path: Path,
    figure_paths: dict[str, Path],
    primary_deformable_method: str,
    deformable_transform_path: Path,
    selection_rule: str,
    summary: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Fill the Task 6 fields of ``validation_and_deformable`` in metadata_contract.json.

    ``summary`` maps method name -> headline metrics (rounded to 6 decimals when written).
    """
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)

    block = contract.setdefault("validation_and_deformable", {})
    block["landmarks_mri_path"] = to_relative_posix(landmarks_mri_path, repo_root)
    block["landmarks_pli_path"] = to_relative_posix(landmarks_pli_path, repo_root)
    block["metrics_csv_path"] = to_relative_posix(summary_csv_path, repo_root)
    block["tre_table_path"] = to_relative_posix(tre_table_path, repo_root)
    block["overlap_table_path"] = to_relative_posix(overlap_table_path, repo_root)
    block["figure_paths"] = {name: to_relative_posix(path, repo_root) for name, path in figure_paths.items()}
    block["primary_deformable_method"] = primary_deformable_method
    block["deformable_transform_path"] = to_relative_posix(deformable_transform_path, repo_root)
    block["selection_rule"] = selection_rule
    block["summary"] = {
        method: {key: round(float(value), 6) for key, value in metrics.items()} for method, metrics in summary.items()
    }

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract


def update_sensitivity_contract(
    contract_path: Path,
    repo_root: Path,
    runs_csv_path: Path,
    summary_csv_path: Path,
    figure_paths: dict[str, Path],
    n_registrations: int,
    findings: dict[str, Any],
    recommended_overrides: dict[str, Any],
) -> dict[str, Any]:
    """Record Task 7 outputs in the ``sensitivity`` block of metadata_contract.json (defaults are not changed)."""
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)

    block = contract.setdefault("sensitivity", {})
    block["runs_csv_path"] = to_relative_posix(runs_csv_path, repo_root)
    block["summary_csv_path"] = to_relative_posix(summary_csv_path, repo_root)
    block["figure_paths"] = {name: to_relative_posix(path, repo_root) for name, path in figure_paths.items()}
    block["n_registrations"] = int(n_registrations)
    block["findings"] = findings
    block["recommended_overrides"] = recommended_overrides

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract


def update_similarity_metric_contract(
    contract_path: Path,
    repo_root: Path,
    runs_csv_path: Path,
    summary_csv_path: Path,
    figure_path: Path,
    findings: dict[str, Any],
) -> dict[str, Any]:
    """Record the Task 9 similarity-metric comparison in the ``similarity_metrics`` block (defaults unchanged)."""
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)

    block = contract.setdefault("similarity_metrics", {})
    block["runs_csv_path"] = to_relative_posix(runs_csv_path, repo_root)
    block["summary_csv_path"] = to_relative_posix(summary_csv_path, repo_root)
    block["figure_path"] = to_relative_posix(figure_path, repo_root)
    block["findings"] = findings

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract
