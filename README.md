# Cross-Modal Brain Registration: MRI to Polarized Light Imaging (PLI)

Reproducible registration and validation pipeline aligning post-mortem human *corpus callosum* MRI data with higher-resolution Polarized Light Imaging (PLI) sections from the Oxford Digital Brain Bank.

## Project Scope

- **Objective:** Transfer anatomical information from diffusion/structural MRI (`0.4 mm/voxel`) to high-resolution PLI (`0.004 mm/pixel`) while handling the `100:1` resolution gap and cross-modal contrast differences.
- **Architecture:** Data-science workflow separating reusable Python helper modules (`src/<stage>/`) from interactive execution and analysis notebooks (`notebooks/01_*.ipynb`–`08_*.ipynb`).
- **POC Specification & Task Tracking:** See [`POC.md`](POC.md) for the full 8-task workflow, technical decision log, and Task 4 handoff criteria.
- **Data Contract:** [`metadata_contract.json`](metadata_contract.json) stores shared relative paths, physical spacing, subsampling levels, and transform paths across all pipeline stages.

## Repository Structure

```text
mri-pli-registration/
├── data/
│   ├── raw/                      # Local raw data (ignored by Git) + DATA_SOURCE.md
│   ├── processed/                # Normalized 2D NIfTI images in a common physical frame
│   ├── subsampled/               # Multi-resolution PLI pyramid for registration & sensitivity tests
│   └── landmarks/                # Task 6 MRI / PLI validation landmarks (tracked in Git)
├── notebooks/
│   ├── 01_explore.ipynb          # Task 1: Dataset exploration
│   ├── 02_preprocess.ipynb       # Task 2: Preprocessing & physical coordinate frame
│   ├── 03_subsample.ipynb        # Task 3: PLI subsampling pyramid
│   ├── 04_baseline_reg.ipynb     # Task 4: POC baseline registration — Rigid + Affine, handoff audit
│   ├── 05_deformable.ipynb       # Task 5: Deformable registration (B-Spline, SyN) & cross-modal metrics
│   ├── 06_validate.ipynb         # Task 6: Landmark (TRE) & overlap (Dice, HD95, ASSD) validation
│   ├── 07_sensitivity.ipynb      # Task 7: Repeatability, resolution, start-pose & hyperparameter sensitivity
│   ├── 08_visualize.ipynb        # Task 8: Visual comparison of all methods & failure case analysis
│   └── 09_similarity_metrics.ipynb  # Task 9: Similarity metric driving the registration (requirements review)
├── results/
│   ├── figures/                  # Overview plots, QC checks, overlays, checkerboards, contours
│   ├── metrics/                  # Physical-space audit (4B), deformable metrics (5), validation tables (TRE, DSC, HD95, ASD)
│   └── transforms/               # Estimated Rigid, Affine, and deformable transforms (ignored by Git)
├── src/
│   ├── explore/                  # Task 1 helpers: loaders, intensity stats, plotting, contract
│   ├── preprocess/               # Task 2 helpers: MRI/PLI preprocessing, 2D physical frame, QC
│   ├── subsample/                # Task 3 helpers: anti-aliased PLI downsampling & contract QC
│   ├── registration/             # Tasks 4–5 helpers: Rigid, Affine, physical-space audit, B-Spline, SyN, MI/NMI/NCC metrics
│   ├── validation/               # Tasks 6–7 helpers: landmarks, TRE, Dice, HD95, ASSD, sensitivity experiments
│   └── visualization/            # Task 8 helpers: overlays, checkerboards, contours, failure-case figures
├── metadata_contract.json        # Shared pipeline configuration and artifact registry
├── POC.md                        # Proof of Concept specification and handoff checklist
├── pyproject.toml                # Project configuration and Python dependencies
├── uv.lock                       # Locked dependency versions
└── README.md
```

## Environment Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for Python environment and dependency management (Python `>= 3.10`).

```bash
uv sync
```

This creates `.venv/` and installs exact pinned versions from `uv.lock`.

## Dataset Setup

Raw imaging files are excluded from version control due to file size. Follow [`data/raw/DATA_SOURCE.md`](data/raw/DATA_SOURCE.md) to download the Oxford Digital Brain Bank *Human Callosum MRI-PLI-Histology* (`sample1`) archives and extract them into `data/raw/sample1/`.

## Pipeline Usage

Launch JupyterLab inside the managed `uv` environment:

```bash
uv run jupyter lab
```

Run notebooks sequentially from `notebooks/`:

1. `01_explore.ipynb` — inspects raw MRI/PLI data, saves overview figures, and populates the `dataset` block of `metadata_contract.json`.
2. `02_preprocess.ipynb` — extracts and normalizes MRI slice `z = 5` and full-resolution PLI into a shared centered 2D physical frame (`data/processed/`), saves QC check, and updates `metadata_contract.json`.
3. `03_subsample.ipynb` — generates anti-aliased subsampled PLI levels (`100x`, `50x`, `25x`) in `data/subsampled/`, saves pyramid QC, and updates `metadata_contract.json`.
4. `04_baseline_reg.ipynb` — runs Rigid (`Euler2DTransform`) and Affine (`AffineTransform(2)`) registration using SimpleITK and Mattes Mutual Information, applies the physical transform to full-resolution PLI, saves transforms and POC overlay check, and updates `metadata_contract.json`. All registration hyperparameters are read from `baseline_registration.parameters` in the contract; section 6 runs the Task 4B physical-space audit and saves `results/metrics/sample1_physical_space_audit.csv` (the notebook stops if any check fails).
5. `05_deformable.ipynb` — refines the Affine baseline with B-Spline (SimpleITK) and SyN (ANTsPy), scores Identity / Rigid / Affine / B-Spline / SyN with MI, NMI, NCC and Mattes MI (`results/metrics/sample1_deformable_metrics.csv`), checks topology (Jacobian) and full-resolution mapping, saves overlay and deformation-field figures and the transforms, and fills the `deformable_registration` block of `metadata_contract.json` (hyperparameters in `deformable_registration.parameters`).
6. `06_validate.ipynb` — validates Identity / Rigid / Affine / B-Spline / SyN independently of the optimized metrics: TRE on MRI / PLI landmarks from `data/landmarks/` (two raters, `results/metrics/sample1_tre.csv`) and Dice / HD95 / ASSD of independently segmented corpus callosum masks (`results/metrics/sample1_overlap.csv`), writes `results/metrics/validation_summary.csv` and figures, selects the primary deformable method by TRE, and fills `validation_and_deformable` in `metadata_contract.json`.
7. `07_sensitivity.ipynb` — reruns the full Rigid → Affine → B-Spline / SyN chain ~250 times (about 10 minutes) under start-pose jitter ensembles to measure the run-to-run noise band, the effect of the PLI subsampling level, the capture range for wrong start poses and one-at-a-time hyperparameter changes, scores every run with the Task 6 TRE / Dice / ASSD, saves `results/metrics/sample1_sensitivity_{runs,summary}.csv` and figures, and records findings plus a candidate configuration in the `sensitivity` block of `metadata_contract.json` (pipeline defaults unchanged).
8. `08_visualize.ipynb` — draws every registration result on the full-resolution PLI (overlay, checkerboard, MRI edges; zoomed regions; MRI contours on native `0.004 mm` PLI), analyses failure cases (landmark error vectors, Task 7 wrong starts, deformation hot spots, default vs candidate configuration), saves `results/figures/08_*.png` and fills the `visualization` block of `metadata_contract.json`.
9. `09_similarity_metrics.ipynb` — reruns the pipeline (~3.5 minutes) with the registration driven by different similarity metrics (Mattes MI, joint-histogram MI, Correlation, local correlation; SyN mattes / CC / meansquares) as start-jitter ensembles, scores them with the Task 6 TRE / Dice, saves `results/metrics/sample1_similarity_metrics_{runs,summary}.csv` and a figure, and fills the `similarity_metrics` block of `metadata_contract.json`. See section 8 of [`POC.md`](POC.md) for the results summary against `project4.md`. See [`POC.md`](POC.md) for current task status and acceptance criteria.

## Git Workflow

- `main`: stable releases (merged via Pull Request).
- Feature branches: `feat/task<N>-<short-name>`

## Data Reference

Mollink, J., Kleinnijenhuis, M., van Cappellen van Walsum, A.-M., Sotiropoulos, S. N., Cottaar, M., Mirfin, C., Heinrich, M. P., Jenkinson, M., Pallebage-Gamarallage, M., Ansorge, O., Jbabdi, S., & Miller, K. L. (2017). *Evaluating fibre orientation dispersion in white matter: Comparison of diffusion MRI, histology and polarized light imaging.* NeuroImage, 157, 561–574. https://doi.org/10.1016/j.neuroimage.2017.06.001