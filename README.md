# Cross-Modal Brain Registration: MRI to Polarized Light Imaging (PLI)

Reproducible registration and validation pipeline aligning post-mortem human *corpus callosum* MRI data with higher-resolution Polarized Light Imaging (PLI) sections from the Oxford Digital Brain Bank.

## Project Scope

* **Objective:** Transfer anatomical information from structural/diffusion MRI (`0.4 mm/voxel`) to high-resolution PLI (`0.004 mm/pixel`) while handling the `100:1` resolution gap and cross-modal contrast differences.
* **POC Specification & Task Tracking:** See [`POC.md`](POC.md) for the full 8-task workflow, technical decision log, and Task 4 handoff criteria.
* **Data Contract:** [`metadata_contract.json`](metadata_contract.json) stores shared relative paths, physical spacing, subsampling levels, and transform paths across all pipeline stages.

## Repository Structure

```text
mri-pli-registration/
├── data/
│   ├── raw/                  # Local raw data (ignored by Git) + DATA_SOURCE.md
│   ├── processed/            # Normalized 2D/3D NIfTI images in a common physical frame
│   └── subsampled/           # Multi-resolution PLI pyramid for registration & sensitivity tests
├── notebooks/
│   └── 01_explore.ipynb      # Interactive dataset exploration (Task 1)
├── results/
│   ├── figures/              # Overview plots, overlays, checkerboards, contour comparisons
│   ├── metrics/              # Quantitative validation tables (TRE, DSC, HD95, ASD)
│   └── transforms/           # Estimated Rigid, Affine, and deformable transforms (ignored by Git)
├── src/
│   ├── explore/              # Modular loaders, intensity stats, plotting, and contract helpers
│   ├── 02_preprocess.py      # Task 2 preprocessing (upcoming)
│   ├── 03_subsample.py       # Task 3 PLI subsampling pyramid (upcoming)
│   ├── 04_baseline_reg.py    # Task 4 POC baseline registration: Rigid + Affine (upcoming)
│   ├── 05_deformable.py      # Task 5 deformable registration & metric comparison (upcoming)
│   ├── 06_validate.py        # Task 6 landmark & boundary validation (upcoming)
│   ├── 07_sensitivity.py     # Task 7 subsampling & initialization sensitivity analysis (upcoming)
│   └── 08_visualize.py       # Task 8 final visual evaluation & failure cases (upcoming)
├── metadata_contract.json    # Shared pipeline configuration and artifact registry
├── POC.md                    # Proof of Concept specification and handoff checklist
├── requirements.txt          # Python dependencies
└── README.md
```

## Environment Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for Python environment and dependency management (Python `>= 3.10`).

```bash
uv sync
```

This creates `.venv/` and installs exact pinned versions from `uv.lock`.

## Pipeline Usage

### Task 1: Dataset Exploration

Interactive inspection via JupyterLab:

```bash
uv run jupyter lab notebooks/01_explore.ipynb
```

## Dataset Setup

Raw imaging files are excluded from version control due to file size. Follow [`data/raw/DATA_SOURCE.md`](data/raw/DATA_SOURCE.md) to download the Oxford Digital Brain Bank *Human Callosum MRI-PLI-Histology* (`sample1`) archives and extract them into `data/raw/sample1/`.

## Pipeline Usage

### Task 1: Dataset Exploration

Interactive inspection via JupyterLab:

```bash
jupyter lab notebooks/01_explore.ipynb
```

Or via CLI (updates `metadata_contract.json` and saves `results/figures/01_explore_overview.png`):

```bash
python src/01_explore.py \
  --mri data/raw/sample1/MRI/DiffusionTensor/dti_FA.nii.gz \
  --pli data/raw/sample1/PLI/Retardance/Retardance_09.tif \
  --subject-id sample1 \
  --pli-channel retardance \
  --pli-spacing 0.004 0.004
```

### Tasks 2–8

Subsequent stages (`02_preprocess.py` through `08_visualize.py`) read their input paths and physical metadata directly from `metadata_contract.json`. Refer to [`POC.md`](POC.md) for current task status and acceptance criteria.

## Git Workflow

* `main`: stable releases (merged via Pull Request).
* Feature branches: `feat/task<N>-<short-name>`

## Data Reference

Mollink, J., Kleinnijenhuis, M., van Cappellen van Walsum, A.-M., Sotiropoulos, S. N., Cottaar, M., Mirfin, C., Heinrich, M. P., Jenkinson, M., Pallebage-Gamarallage, M., Ansorge, O., Jbabdi, S., & Miller, K. L. (2017). *Evaluating fibre orientation dispersion in white matter: Comparison of diffusion MRI, histology and polarized light imaging.* NeuroImage, 157, 561–574. https://doi.org/10.1016/j.neuroimage.2017.06.001
