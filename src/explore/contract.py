"""Helpers for reading and updating metadata_contract.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def to_relative_posix(path_value: str | Path, base_dir: Path) -> str:
    """Convert a path into a portable POSIX path relative to base_dir (repo root)."""
    p = Path(path_value)
    base = base_dir.resolve()

    if not p.is_absolute():
        if (base / p).exists():
            return p.as_posix()
        p = p.resolve()
    else:
        p = p.resolve()

    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        return p.as_posix()


def load_contract(contract_path: Path) -> dict[str, Any]:
    """Load metadata_contract.json or initialize a minimal structure if empty/missing."""
    contract_path = Path(contract_path)
    if contract_path.exists() and contract_path.stat().st_size > 0:
        with contract_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"project": "MRI-to-PLI-Registration", "dataset": {}}


def update_dataset_contract(
    contract_path: Path,
    subject_id: str,
    mri_info: dict[str, Any],
    pli_info: dict[str, Any] | None = None,
    pli_channel: str = "transmittance",
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Update subject_id and dataset fields in metadata_contract.json using relative paths."""
    contract_path = Path(contract_path).resolve()
    root_dir = base_dir.resolve() if base_dir is not None else contract_path.parent
    contract = load_contract(contract_path)

    contract["subject_id"] = subject_id
    dataset = contract.setdefault("dataset", {})
    dataset["mri_raw_path"] = to_relative_posix(mri_info["path"], root_dir)
    dataset["mri_spacing_mm"] = mri_info["spacing_mm"]
    dataset["mri_dimensions"] = mri_info["dimensions"]

    if pli_info is not None:
        dataset["pli_raw_path"] = to_relative_posix(pli_info["path"], root_dir)
        dataset["pli_selected_channel"] = pli_channel
        dataset["pli_original_spacing_mm"] = pli_info["spacing_mm"]
        dataset["pli_original_dimensions"] = pli_info["dimensions"]

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract
