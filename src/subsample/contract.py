"""Contract update helper for Task 3 PLI subsampling outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.preprocess.io_space import load_contract, to_relative_posix


def _serialize_records(records: list[dict[str, Any]], repo_root: Path) -> list[dict[str, Any]]:
    serialized = []
    for rec in records:
        serialized.append(
            {
                "name": rec["name"],
                "scale_factor": int(rec["scale_factor"]),
                "spacing_mm": rec["spacing_mm"],
                "dimensions": rec["dimensions"],
                "path": to_relative_posix(rec["path"], repo_root),
            }
        )
    return serialized


def update_subsampling_contract(
    contract_path: Path,
    repo_root: Path,
    primary_records: list[dict[str, Any]],
    default_poc_level: str = "low_mri_matched",
    secondary_channel: str | None = None,
    secondary_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Update the 'subsampling' block in metadata_contract.json using relative paths."""
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)

    sub_block: dict[str, Any] = {
        "default_poc_level": default_poc_level,
        "anti_aliased": True,
        "levels": _serialize_records(primary_records, repo_root),
    }

    if secondary_channel and secondary_records:
        sub_block["secondary_channel"] = secondary_channel
        sub_block["secondary_levels"] = _serialize_records(secondary_records, repo_root)

    contract["subsampling"] = sub_block

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract
