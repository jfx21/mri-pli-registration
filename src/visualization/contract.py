"""Contract update helper for Task 8 visualization outputs (``visualization`` block)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.preprocess.io_space import load_contract, to_relative_posix


def update_visualization_contract(
    contract_path: Path,
    repo_root: Path,
    figure_paths: dict[str, Path],
    failure_cases: dict[str, dict[str, Any]],
    display_spacing_mm: float,
) -> dict[str, Any]:
    """Record Task 8 figure paths and the re-registered failure cases in metadata_contract.json."""
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)

    block = contract.setdefault("visualization", {})
    block["display_spacing_mm"] = float(display_spacing_mm)
    block["figure_paths"] = {name: to_relative_posix(path, repo_root) for name, path in figure_paths.items()}
    block["failure_cases"] = failure_cases

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract
