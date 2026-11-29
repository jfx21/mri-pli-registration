# POC: Cross-Modal Brain Registration (MRI to PLI)

This document defines the minimal Proof of Concept (POC) scope, task division across two contributors, and the data contract required for a clean handoff at Task 4.

## 1. Project Objective and POC Scope

* **Main Objective:** Develop and evaluate a registration pipeline aligning structural MRI brain images with higher-resolution Polarized Light Imaging (PLI) data from the Oxford Digital Brain Bank (at least 1 human *corpus callosum* sample).
* **POC Goal (Task 4 Boundary):** Verify technical feasibility of cross-modal registration (Rigid + Affine) on one selected sample in a consistent physical coordinate system, confirming that the estimated transform can be applied back to the original full-resolution PLI image.
* **Tech Stack (to be finalized in Task 4A):**
  * [ ] SimpleITK
  * [ ] ANTsPy (`antspyx`)
  * Working image format: `.nii.gz` (preserving physical `spacing`, `origin`, and `direction` metadata).

---

## 2. Task Breakdown and Sequential Workflow

| Task | Scope | Owner | Script / Artifact | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Oxford Digital Brain Bank exploration, *corpus callosum* sample selection, metadata inspection | Contributor 1 | `src/01_explore.py` | [ ] To Do |
| **2** | MRI and PLI preprocessing, PLI channel selection, coordinate system standardization | Contributor 1 | `src/02_preprocess.py` | [ ] To Do |
| **3** | PLI subsampling to MRI-compatible resolution (minimum 3 resolution levels) | Contributor 1 | `src/03_subsample.py` | [ ] To Do |
| **4A** | Baseline Rigid + Affine registration, transform export, `metadata_contract.json` update | Contributor 1 | `src/04_baseline_reg.py` | [ ] To Do |
| **4B** | POC handoff verification, physical space audit, pipeline parameterization | Contributor 2 | `src/04_baseline_reg.py` | [ ] Waiting on 4A |
| **5** | Deformable registration (SyN / B-Spline), cross-modal similarity metric evaluation (MI, NMI, NCC) | Contributor 2 | `src/05_deformable.py` | [ ] Pending |
| **6** | Independent quantitative validation (anatomical landmarks, TRE, Dice, HD95, ASD) | Contributor 2 | `src/06_validate.py` | [ ] Pending |
| **7** | Sensitivity analysis (subsampling resolution, initialization perturbations, hyperparameters) | Contributor 2 | `src/07_sensitivity.py` | [ ] Pending |
| **8** | Visualization (side-by-side, overlays, checkerboards, contours) and failure case analysis | Contributor 2 | `src/08_visualize.py` | [ ] Pending |

---

## 3. Selected Dataset Summary (Completed in Task 1)

| Parameter | MRI | PLI (Original) | PLI (Subsampled - POC Base) |
| :--- | :--- | :--- | :--- |
| **Sample / Resource ID** | `TBD` | `TBD` | `TBD` |
| **Anatomical Region** | Corpus callosum | Corpus callosum | Corpus callosum |
| **Source Format** | `TBD` | `TBD` | `.nii.gz` |
| **Dimensions (px / vox)** | `TBD` | `TBD` | `TBD` |
| **Spatial Spacing (mm)** | `TBD` | `TBD` | `TBD` |
| **Selected Channel / Contrast** | `TBD` | `TBD` (e.g. transmittance / retardance) | Matches original |
| **Initial Alignment Status** | `TBD` | `TBD` | Standardized |

---

## 4. Data Contract

All artifacts produced up to Task 4A must adhere to the following rules:

1. **Physical Units:** All processed images in `data/processed/` and `data/subsampled/` are stored as `.nii.gz` with accurate physical `spacing` in millimeters.
2. **Original Data Preservation:** Full-resolution PLI images remain unmodified; estimated transforms must map cleanly onto full-resolution PLI in physical space.
3. **Naming Convention:**
   * Processed MRI: `data/processed/{subject_id}_mri.nii.gz`
   * Processed PLI (full resolution): `data/processed/{subject_id}_pli_{channel}_full.nii.gz`
   * Subsampled PLI levels: `data/subsampled/{subject_id}_pli_{channel}_scale_{factor}x.nii.gz`
   * Baseline transforms: `results/transforms/{subject_id}_rigid.tfm` and `{subject_id}_affine.tfm` (or `.mat` for ANTs)
4. **Central Registry:** All file paths, subsampling factors, and image metadata are recorded in `metadata_contract.json`.

---

## 5. POC Acceptance Criteria (Task 4 Handoff)

Task 4A is complete when all of the following conditions are met:

- [ ] Selected human *corpus callosum* sample from the Oxford Digital Brain Bank is documented in Section 3 and `data/raw/DATA_SOURCE.md`.
- [ ] Scripts `01`–`03` deterministically generate all expected files in `data/processed/` and `data/subsampled/`.
- [ ] At least 3 PLI subsampling levels are generated for downstream sensitivity analysis.
- [ ] `src/04_baseline_reg.py` runs end-to-end without errors and performs Rigid + Affine registration using a cross-modal metric (e.g. Mattes Mutual Information).
- [ ] The resulting transform is successfully applied to the full-resolution PLI image with valid physical alignment (no 90/180-degree flips or scale mismatches).
- [ ] At least one sanity-check visualization (`results/figures/poc_overlay_check.png`) is saved showing MRI overlaid with registered PLI.
- [ ] `metadata_contract.json` is populated and committed to the repository.

---

## 6. Git Workflow

* `main` — stable project state (merged via Pull Request after verification).
* `dev` — shared integration branch.
* Task 1–4A branches: `feat/task1-explore`, `feat/task2-preprocess`, `feat/task3-subsample`, `feat/task4-poc`.
* Task 4B–8 branches: `feat/task4-setup`, `feat/task5-deformable`, `feat/task6-validation`, `feat/task7-sensitivity`, `feat/task8-visualization`.
* **Large files policy:** `data/` and `results/transforms/` are excluded via `.gitignore`. Raw files are downloaded independently using exact paths defined in `data/raw/DATA_SOURCE.md`.

---

## 7. Technical Decision and Risk Log

| Date | Decision / Risk | Rationale / Mitigation Plan | Author |
| :--- | :--- | :--- | :--- |
| `YYYY-MM-DD` | 2D-to-2D (selected MRI slice) vs 2D-to-3D registration | To be decided after inspecting raw geometry in Task 1 | Contributor 1 |
| `YYYY-MM-DD` | PLI reference channel selection (transmittance vs retardance) | Depends on *corpus callosum* boundary visibility relative to MRI contrast | Contributor 1 |
