"""Task 1 exploration package for MRI and PLI datasets."""

from .contract import load_contract, update_dataset_contract
from .loaders import inspect_image, inspect_nifti, inspect_tiff, list_imaging_files
from .plotting import (
    extract_2d_preview,
    plot_intensity_histogram,
    plot_mri_orthogonal,
    plot_mri_slice_grid,
    plot_overview,
)
from .stats import (
    assess_alignment,
    compute_intensity_stats,
    print_alignment_summary,
    print_image_summary,
)

__all__ = [
    "assess_alignment",
    "compute_intensity_stats",
    "extract_2d_preview",
    "inspect_image",
    "inspect_nifti",
    "inspect_tiff",
    "list_imaging_files",
    "load_contract",
    "plot_intensity_histogram",
    "plot_mri_orthogonal",
    "plot_mri_slice_grid",
    "plot_overview",
    "print_alignment_summary",
    "print_image_summary",
    "update_dataset_contract",
]
