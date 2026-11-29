"""Physical 2D coordinate standardization, SimpleITK NIfTI I/O, and contract helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk


def to_relative_posix(path_value: str | Path, base_dir: Path) -> str:
    """Convert a path into a portable POSIX path relative to base_dir."""
    p = Path(path_value)
    base = base_dir.resolve()
    p = (base / p).resolve() if not p.is_absolute() else p.resolve()
    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        return p.as_posix()


def resolve_repo_path(path_value: str | Path, repo_root: Path) -> Path:
    """Resolve a path relative to repo_root if not already absolute."""
    p = Path(path_value)
    return p if p.is_absolute() else (repo_root / p).resolve()


def array_to_centered_sitk_2d(
    array_yx: np.ndarray,
    spacing_xy_mm: tuple[float, float],
) -> sitk.Image:
    """Wrap a 2D (rows, cols) numpy array into a SimpleITK image centered at physical (0, 0) mm."""
    if array_yx.ndim != 2:
        raise ValueError(f"Expected 2D array (rows, cols), got shape {array_yx.shape}.")

    img = sitk.GetImageFromArray(np.ascontiguousarray(array_yx))
    size_x, size_y = img.GetSize()
    sx, sy = float(spacing_xy_mm[0]), float(spacing_xy_mm[1])

    img.SetSpacing((sx, sy))
    img.SetOrigin((-0.5 * (size_x - 1) * sx, -0.5 * (size_y - 1) * sy))
    img.SetDirection((1.0, 0.0, 0.0, 1.0))
    return img


def save_sitk_image(image: sitk.Image, output_path: Path) -> Path:
    """Write a SimpleITK image to disk, creating parent directories if needed."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(output_path), useCompression=True)
    return output_path


def load_contract(contract_path: Path) -> dict[str, Any]:
    """Load metadata_contract.json."""
    with Path(contract_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def update_preprocessing_contract(
    contract_path: Path,
    repo_root: Path,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Update the 'preprocessing' block in metadata_contract.json using relative paths."""
    contract_path = Path(contract_path).resolve()
    contract = load_contract(contract_path)
    pre = contract.setdefault("preprocessing", {})

    for key, value in updates.items():
        pre[key] = to_relative_posix(value, repo_root) if isinstance(value, Path) else value

    with contract_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)

    return contract
