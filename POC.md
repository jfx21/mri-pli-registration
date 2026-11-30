# POC: Cross-Modal Brain Registration (MRI to PLI)

This document defines the minimal Proof of Concept (POC) scope, task division across two contributors, and the data contract required for a clean handoff at Task 4.

## 1. Project Objective and POC Scope

* **Main Objective:** Develop and evaluate a registration pipeline aligning structural/diffusion MRI brain images with higher-resolution Polarized Light Imaging (PLI) data from the Oxford Digital Brain Bank (at least 1 human *corpus callosum* sample).
* **POC Goal (Task 4 Boundary):** Verify technical feasibility of cross-modal registration (Rigid + Affine) on one selected sample in a consistent physical coordinate system, confirming that the estimated transform can be applied back to the original full-resolution PLI image.
* **Workflow & Stack:**
  * Execution notebooks in `notebooks/01_*.ipynb`–`09_*.ipynb` calling reusable helper packages in `src/<module>/`.
  * Environment managed via `uv` (`pyproject.toml` + `uv.lock`).
  * Working image format: 2D `.nii.gz` (preserving physical `spacing`, `origin`, and `direction` via SimpleITK).
  * Registration backend (to be finalized in Task 4A):
    * [x] SimpleITK
    * [x] ANTsPy (`antspyx`)

---

## 2. Task Breakdown and Sequential Workflow

| Task | Scope | Owner | Notebook / Module | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Oxford Digital Brain Bank exploration, *corpus callosum* sample selection, metadata inspection | Contributor 1 | `notebooks/01_explore.ipynb`, `src/explore/` | [x] Done |
| **2** | MRI and PLI preprocessing, PLI channel selection, centered 2D physical coordinate frame | Contributor 1 | `notebooks/02_preprocess.ipynb`, `src/preprocess/` | [x] Done |
| **3** | PLI subsampling to MRI-compatible resolution (minimum 3 resolution levels) | Contributor 1 | `notebooks/03_subsample.ipynb`, `src/subsample/` | [x] Done |
| **4A** | Baseline Rigid + Affine registration, transform export, `metadata_contract.json` update | Contributor 1 | `notebooks/04_baseline_reg.ipynb`, `src/registration/` | [x] Done |
| **4B** | POC handoff verification, physical space audit, pipeline parameterization | Contributor 2 | `notebooks/04_baseline_reg.ipynb`, `src/registration/` | [x] Done |
| **5** | Deformable registration (SyN / B-Spline), cross-modal similarity metric evaluation (MI, NMI, NCC) | Contributor 2 | `notebooks/05_deformable.ipynb`, `src/registration/` | [x] Done |
| **6** | Independent quantitative validation (anatomical landmarks, TRE, Dice, HD95, ASD) | Contributor 2 | `notebooks/06_validate.ipynb`, `src/validation/` | [x] Done |
| **7** | Sensitivity analysis (subsampling resolution, initialization perturbations, hyperparameters) | Contributor 2 | `notebooks/07_sensitivity.ipynb`, `src/validation/` | [x] Done |
| **8** | Visualization (side-by-side, overlays, checkerboards, contours) and failure case analysis | Contributor 2 | `notebooks/08_visualize.ipynb`, `src/visualization/` | [x] Done |
| **9** | Requirements review against `project4.md`: similarity metric driving the registration, single-section limitation, results summary | Contributor 2 | `notebooks/09_similarity_metrics.ipynb`, `src/registration/`, `src/validation/` | [x] Done |

---

## 3. Selected Dataset Summary (Completed in Task 1)

| Parameter | MRI | PLI (Original) | PLI (Subsampled - POC Base) |
| :--- | :--- | :--- | :--- |
| **Sample / Resource ID** | `sample1` (Mollink et al., 2017) | `sample1` (`*_09.tif`) | `sample1` (`scale_100x`) |
| **Anatomical Region** | Corpus callosum (coronal slab) | Corpus callosum (section 09/17) | Corpus callosum |
| **Source Format** | NIfTI (`.nii.gz`) | TIFF (`.tif`) | `.nii.gz` |
| **Dimensions (px / vox)** | `128 x 96 x 10` (slice `z=5`: `96 x 128` after `rot90`) | `6311 x 10512` | `~63 x 105` |
| **Spatial Spacing (mm)** | `[0.4, 0.4, 0.4]` | `[0.004, 0.004]` (overrides 72 DPI TIFF tag) | `[0.4, 0.4]` |
| **Selected Channel / Contrast** | `dti_FA` (primary), `dti_S0` (secondary) | `Retardance` (primary), `Transmittance` (secondary) | Matches original |
| **Initial Alignment Status** | Oriented via `np.rot90` on axis-2 slice | Matches rotated MRI orientation; no mirror flip | Centered physical 2D origin |

---

## 4. Data Contract

All artifacts produced up to Task 4A must adhere to the following rules:

1. **Physical Units:** All processed images in `data/processed/` and `data/subsampled/` are stored as 2D `.nii.gz` with accurate physical `spacing` in millimeters and centered physical origin `(0.0, 0.0)`.
2. **Original Data Preservation:** Full-resolution PLI images remain unmodified in pixel count and spacing (`0.004 mm/px`); estimated transforms must map cleanly onto full-resolution PLI in physical space.
3. **Naming Convention:**
   * Processed MRI: `data/processed/{subject_id}_mri.nii.gz` (plus `_mri_mask.nii.gz`, `_mri_s0.nii.gz`)
   * Processed PLI (full resolution): `data/processed/{subject_id}_pli_{channel}_full.nii.gz`
   * Subsampled PLI levels: `data/subsampled/{subject_id}_pli_{channel}_scale_{factor}x.nii.gz`
   * Validation landmarks (Task 6, tracked in Git): `data/landmarks/{subject_id}_landmarks_mri.csv` and `{subject_id}_landmarks_pli.csv` (physical mm in each image's own frame, one row per landmark and rater)
   * Baseline transforms: `results/transforms/{subject_id}_rigid.tfm` and `{subject_id}_affine.tfm` (or `.mat` for ANTs)
   * Deformable transforms (Task 5): `results/transforms/{subject_id}_bspline.tfm` (composite Affine + B-Spline) and `{subject_id}_syn_warp.nii.gz` (ANTs SyN forward warp, applied after `{subject_id}_affine.tfm`)
4. **Central Registry:** All relative POSIX paths, subsampling factors, and image metadata are recorded in `metadata_contract.json`.

---

## 5. POC Acceptance Criteria (Task 4 Handoff)

Task 4A is complete when all of the following conditions are met:

- [x] Selected human *corpus callosum* sample from the Oxford Digital Brain Bank is documented in Section 3 and `data/raw/DATA_SOURCE.md`.
- [x] Notebooks `01_explore.ipynb`–`03_subsample.ipynb` deterministically generate all expected files in `data/processed/` and `data/subsampled/`.
- [x] At least 3 PLI subsampling levels (`100x`, `50x`, `25x`) are generated for downstream sensitivity analysis.
- [x] `notebooks/04_baseline_reg.ipynb` (backed by `src/registration/`) runs end-to-end without errors and performs Rigid + Affine registration using a cross-modal metric (e.g., Mattes Mutual Information).
- [x] The resulting transform is successfully applied to the full-resolution PLI image with valid physical alignment (no 90/180-degree flips or scale mismatches).
- [x] At least one sanity-check visualization (`results/figures/poc_overlay_check.png`) is saved showing MRI overlaid with registered PLI.
- [x] `metadata_contract.json` is populated with relative paths and committed to the repository.

---

## 6. Git Workflow

* `main` — stable project state (merged via Pull Request after verification).
* Feature branches: `feat/task<N>-<short-name>` (e.g., `feat/task2-preprocess`, `feat/task4-poc`, `feat/task5-deformable`).
* **Large files policy:** `data/raw/`, `data/processed/`, `data/subsampled/` and `results/transforms/` are excluded via `.gitignore` (except `data/raw/DATA_SOURCE.md`). Raw files are downloaded independently using exact paths defined in `data/raw/DATA_SOURCE.md`; all other generated data are recreated by the notebooks. The small Task 6 landmark files in `data/landmarks/` are tracked on purpose: they are manual annotations that cannot be regenerated.

---

## 7. Technical Decision and Risk Log

| Date | Decision / Risk | Rationale / Mitigation Plan | Author |
| :--- | :--- | :--- | :--- |
| `2026-11-29` | Notebook-driven workflow + `src/` helper packages + `uv` | Keeps interactive visual inspection in `notebooks/` while keeping reusable logic clean and testable in `src/`; `uv.lock` ensures reproducible environments. | Contributor 1 |
| `2026-11-29` | 2D-to-2D registration (`z=5` MRI vs PLI section `09`) | MRI slab has only 10 slices (`4.0 mm`); the 17 PLI sections have varying crop sizes and are not pre-stacked into 3D. | Contributor 1 |
| `2026-11-29` | Primary pair: `dti_FA` + `Retardance` | `Transmittance_09` has black rectangular stitching borders on a white background; `dti_FA` and `Retardance` share clean dark backgrounds and strong *corpus callosum* contrast. | Contributor 1 |
| `2026-11-29` | Override PLI TIFF resolution tag to `0.004 mm` | TIFF header stores a default 72 DPI (`0.3528 mm`), yielding meter-scale dimensions; true spacing is `4 µm/px` (exact `100:1` ratio to MRI `0.4 mm`). | Contributor 1 |
| `2026-11-29` | Expected non-linear tissue deformation in upper gyri | Cingulate gyri appear wider/taller in PLI than in MRI due to sectioning distortion; Rigid+Affine covers Task 4 POC, deformable registration required in Task 5. | Contributor 1 |
| `2026-11-29` | Task 4B handoff: `01_explore.ipynb` wrote `dti_S0` + `Transmittance_09` to `dataset` block of `metadata_contract.json` | Contract paths had been corrected manually (`697fe4a`), so a clean re-run of `01`–`04` registered S0 to Transmittance. Fixed in `01_explore.ipynb` by passing `fa_info` / `ret_info` to `update_dataset_contract`; `01`–`04` now regenerate the committed contract paths exactly. | Contributor 2 |
| `2026-11-29` | Task 4B handoff: baseline metrics reproduce within tolerance, not bit-exact across platforms | Clean re-run (Windows 11, SimpleITK `2.5.8`) gives Rigid MI `-0.455418` / Affine MI `-0.495164` vs committed `-0.448859` / `-0.502708`; repeated local runs give a bit-identical Rigid result, while Affine varies at the `~1e-7` level (multithreaded Mattes MI accumulation, 12 threads), and overlays show no visible difference after Rigid and only minor edge differences after Affine. Attributed to platform floating-point / multithreading differences; compare metrics with tolerance (`~0.01`), not equality. | Contributor 2 |
| `2026-11-29` | Task 4B: physical-space audit of all Task 1–4A artifacts (`src/registration/audit.py`, section 6 of `04_baseline_reg.ipynb`) | 109 automated checks: image geometry vs contract (spacing, size, identity direction, centered origin), shared grids, exact `100:1` MRI/PLI ratio and subsampling-level consistency, transform sanity (no reflection, `abs(angle) <= 15°`, scales in `[0.8, 1.25]`, `.tfm` round-trip), and full-res mapping (full-res vs `100x` PLI on MRI grid: NCC `0.9995`, centroid shift `0.0025 mm`). All pass; negative tests (reflection, 90° rotation, 2x scale, wrong spacing, 1 mm shift) fail as expected. Results in `results/metrics/sample1_physical_space_audit.csv` and `baseline_registration.physical_audit_*`. | Contributor 2 |
| `2026-11-29` | Task 4B: registration hyperparameters moved to `baseline_registration.parameters` | Single source of defaults in `src/registration/baseline.py` (`DEFAULT_BASELINE_PARAMETERS`), merged with contract overrides and validated by `resolve_baseline_parameters` (unknown keys raise). Exposes previously hard-coded settings (shrink factors, smoothing sigmas, optimizer tolerances, sampling strategy/seed, interpolator, initializer) for Task 5/7. Defaults reproduce Task 4A results. | Contributor 2 |
| `2026-11-29` | Risk: Affine stage stops at the iteration limit (`300`) on its last level | Rigid converges (`min_step` reached); Affine does not. Check in Task 7 whether a higher `number_of_iterations` changes the result; consider `number_of_threads = 1` there if bit-exact repeatability is required. | Contributor 2 |
| `2026-11-29` | Task 5: both deformable methods start from (and are composed with) the saved Task 4A Affine | B-Spline (SimpleITK, Mattes MI, 10 mm control-point spacing refined 2x, `GradientDescentLineSearch` with `PhysicalShift` scales) and SyN (ANTsPy `SyNOnly`, Mattes MI, `reg_iterations` `[40, 20, 10]`) are optimized on `100x` PLI inside the MRI mask. `LBFGSB` was rejected: SimpleITK cannot re-estimate its scales after B-Spline mesh refinement. Hyperparameters live in `DEFAULT_DEFORMABLE_PARAMETERS` and `deformable_registration.parameters` (validated like Task 4B). | Contributor 2 |
| `2026-11-29` | Task 5: ANTs SyN warp converted to a SimpleITK `DisplacementFieldTransform` | Images are passed to ANTs with identical origin / spacing / direction; the composite (warp first, then Affine) reproduces `ants.apply_transforms` exactly (max difference `0.0`). One transform API for metrics, full-res mapping and Tasks 6–8; the warp is saved ANTs-compatible as `.nii.gz`. | Contributor 2 |
| `2026-11-29` | Task 5 results (`results/metrics/sample1_deformable_metrics.csv`) | MRI-mask MI on `100x` PLI: Affine `0.494`, B-Spline `0.646`, SyN `0.750` (NMI `1.083` / `1.109` / `1.130`, NCC `0.647` / `0.714` / `0.771`); same ranking on full-res PLI. No folding on the whole MRI grid; residual displacement beyond Affine max `1.80 mm` (B-Spline) / `2.72 mm` (SyN). Full-res mapping check (4B rule) passes for both (NCC `>= 0.9994`). Synthetic test: a known smooth deformation is recovered to `0.045 mm` (B-Spline) / `0.054 mm` (SyN) mean residual. | Contributor 2 |
| `2026-11-29` | Risk: Task 5 metrics are not independent validation; SyN may overfit texture | MI / NMI / Mattes MI are what the optimizers maximize on the same pixels, so higher values show convergence, not anatomical accuracy. SyN has a patchy relative Jacobian (`0.37`–`1.85`) and visibly pushes PLI tissue toward the ventricles, while B-Spline stays smooth (`0.66`–`1.10`). The primary deformable method (`validation_and_deformable.deformable_transform_path`) is left empty until Task 6 landmarks / TRE decide; Task 7 should sweep SyN `flow_sigma` / `total_sigma` and B-Spline control-point spacing. | Contributor 2 |
| `2026-11-29` | Risk: Task 5 values depend on the exact Task 4A Affine run | With a fixed `sample1_affine.tfm`, `05_deformable.ipynb` is deterministic (same contract, metrics table and figures). A clean re-run of `01`–`05` regenerates `data/` byte-identically, but the multithreaded Affine changes at the `~1e-8` level, and the deformable stage amplifies this: MI `0.646` → `0.643` (B-Spline), SyN NCC `0.771` → `0.777`, B-Spline min relative Jacobian `0.656` → `0.682`. Conclusions are unchanged (ranking, no folding, full-res checks), so compare Task 5 numbers with tolerance (`~0.01` for metrics, `~0.05` for Jacobian extremes); for bit-exact Tasks 6–7 comparisons, run 04 single-threaded or reuse the same Affine `.tfm`. | Contributor 2 |
| `2026-11-29` | Task 6 landmarks: protocol of 7 landmarks placed on unregistered native images | 4 well-defined points (corpus callosum top on the midline, left / right tip of the dark loop, upper-left dark spot) and 3 ambiguous edge points, reported separately. Dropped after a first round: the bottom tip of the corpus callosum (cut by the PLI image border), the right end of the dark gap (no end in PLI) and the upper-right spot (not visible in MRI). An interactive click tool was tried and dropped (non-expert annotator, ambiguous landmarks); the primary rater (Claude) read coordinates off zoomed native crops with a 0.5 mm grid, and one manual session by Contributor 2 is kept as a second rater. Inter-rater distance on well-defined landmarks: MRI `0.30 mm`, PLI `0.28 mm`; edge landmarks differ by `~2 mm` in PLI. | Contributor 2 |
| `2026-11-29` | Task 6 results (`results/metrics/validation_summary.csv`) | Mean TRE on well-defined landmarks (Claude / Contributor 2): Identity `2.88` / `2.90 mm`, Rigid `1.39` / `1.33`, Affine `0.86` / `0.81`, B-Spline `0.85` / `0.53`, SyN `1.10` / `0.95`. Corpus callosum overlap (independent Otsu segmentations, region where both images have data): Dice `0.59` / `0.73` / `0.75` / `0.77` / `0.80`, ASSD `1.85` / `1.29` / `1.23` / `1.13` / `1.01 mm` (same method order). SyN has the best MI (Task 5) and Dice but a worse TRE than Affine and B-Spline for both raters. | Contributor 2 |
| `2026-11-29` | Primary deformable method: B-Spline (provisional) | Rule fixed before reading the summary: lowest mean TRE on well-defined landmarks, averaged over both raters, among B-Spline / SyN. B-Spline `0.69 mm` vs SyN `1.03 mm`; the margin (`0.34 mm`) only just exceeds the inter-rater distance (`0.28 mm`) with 4 landmarks, so this is weak evidence. Written to `validation_and_deformable.primary_deformable_method` / `deformable_transform_path` (`sample1_bspline.tfm`); B-Spline is also the smoother deformation (Task 5). Task 7 should check whether the choice survives Affine run-to-run noise and hyperparameter changes. | Contributor 2 |
| `2026-11-29` | Limitations of Task 6 validation | (1) The primary landmark rater also wrote the registration code (landmarks placed on unregistered images only; second rater as a check). (2) Only 4 well-defined landmarks on one 2D section: TRE differences below `~0.3 mm` are not resolvable. (3) Overlap metrics use intensity-derived masks, which partly reward the same intensity matching that MI optimizes (favoring SyN); MRI and PLI masks also differ in shape (dim lateral corpus callosum in FA, bright white-matter horns), capping Dice at `~0.8`. (4) HD95 (`4`–`6 mm`) is dominated by those shape differences and is not monotonic in misregistration (a 3 mm shift can lower it); Dice and ASSD respond as expected and are the overlap metrics to use. | Contributor 2 |
| `2026-11-29` | Task 7 method: every setting is run as a start-jitter ensemble | A physically negligible change of the Rigid start pose (`~1e-6` deg / mm) moves the TRE of the result by tenths of a millimeter (the MI optimizers land in different nearby optima), so single runs are not representative. Each setting runs the full chain Rigid → Affine → B-Spline / SyN for 5 jitter seeds (20 for the reference and the candidate), scored by TRE on the well-defined landmarks (mean of both raters) and Dice / ASSD; settings that only change a deformable stage are paired with identical Rigid / Affine runs. SimpleITK runs single-threaded (deterministic); ANTs fixes its thread count at its first call in a process, so SyN is pinned to one thread at the top of `07_sensitivity.ipynb`. Start errors are applied to the Rigid start pose (`register_rigid(initial_transform=...)`); resampling a misaligned copy of the PLI was rejected because the zero padding alone shifted the Affine TRE by `0.76 mm`. 250 pipeline runs in total. | Contributor 2 |
| `2026-11-29` | Task 7 results: noise band, Affine iterations, resolution, capture range (`results/metrics/sample1_sensitivity_summary.csv`) | Default pipeline over 20 jitters, TRE min / median / max: Rigid `1.23` / `1.34` / `1.59 mm`, Affine `0.81` / `1.26` / `1.74`, B-Spline `0.68` / `0.78` / `1.07`, SyN `0.83` / `1.02` / `1.36`: the committed Task 4A Affine (`0.83 mm`) is a favorable draw, the typical Affine TRE is `~1.27 mm`. Single-threaded runs with the same start are bit-identical. Raising the Affine iteration limit to 1000 changes nothing (risk closed). Finer PLI levels give no consistent gain (B-Spline median `0.73` / `0.74` / `0.83 mm` at `100x` / `50x` / `25x`; SyN worse at finer levels): keep the MRI-matched `100x` level. Capture range (recovered = no worse than the default noise band) is asymmetric: rotations `-5°` to `+15°` are recovered, `-10°` only partly, `-15°` and `±20°` not; shifts of `1–2 mm` are recovered except `+2 mm` in y, and at `4 mm` only `+x` / `-y` recover. The centered initializer must therefore start within `~5°` / `~1 mm` to be safe. 9 of 480 stage runs failed, all B-Spline after a diverged Affine. | Contributor 2 |
| `2026-11-29` | Task 7 hyperparameters and candidate configuration (not applied) | 32 histogram bins (instead of 50) for Rigid / Affine remove most of the run-to-run spread: Affine TRE `0.797–0.807 mm` over 20 jitters vs `0.81–1.74 mm` (5449 mask pixels make a 50 × 50 joint histogram too sparse). A coarser B-Spline grid lowers TRE (20 mm: median `0.48 mm`, better in 20/20 paired runs; 5 mm: `+0.37 mm`, overfitting). Affine learning rate helps slightly, SyN field smoothing has no clear effect. Candidate = 32 bins + 20 mm spacing (`sensitivity.recommended_overrides`); defaults are **not** changed because that would alter the Task 4A–6 results under review. B-Spline beats SyN in `89%` of all Task 7 runs (19/20 default, 20/20 candidate), so the Task 6 choice is robust. Caveat: the 20 mm spacing was selected on the same 4 landmarks it is scored on (optimistic); the bin effect is a stability effect visible without landmarks. | Contributor 2 |
| `2026-11-29` | Task 7 fixes in shared code | `register_syn` now accepts the one-element `CompositeTransform` returned by `register_affine` (ANTs could not read it from `.mat`); overlap metrics return NaN distances instead of raising when a failed registration maps a mask out of the compared region. Neither changes any Task 5 / 6 result. | Contributor 2 |
| `2026-11-29` | Task 8 figures (`results/figures/08_*.png`, `notebooks/08_visualize.ipynb`) | All views use the full-resolution PLI mapped into MRI space on a `0.1 mm` grid: one figure per comparison type (overlay, checkerboard, MRI edges on PLI) with an MRI reference panel and one panel per method, zoomed corpus callosum / left-loop regions for Affine, B-Spline and SyN, and a native-PLI view (`0.004 mm/px`) with MRI iso-contours mapped point by point (no inverse transform needed). Only the Task 7 failure cases are re-registered (same deterministic settings and seeds; their TREs match `sample1_sensitivity_runs.csv`). The notebook embeds downscaled JPEG previews; full-resolution PNGs are in `results/figures/`. | Contributor 2 |
| `2026-11-29` | Task 8 failure analysis | (1) Wrong starts that do not recover (`+2 mm` in y, `-4 mm` in x) converge to a false optimum: the PLI corpus callosum is laid onto the wrong bright MRI band, `~8 mm` off; at `-15°` the result is only partly aligned. (2) B-Spline never degrades a good Affine; it only fails (no image overlap) after the Affine has already failed. (3) SyN pushes PLI tissue into the ventricle region and has a patchy Jacobian where B-Spline stays smooth, consistent with its higher MI / Dice but worse TRE (Tasks 5–6). (4) Around the dark loops the MRI dark band lies `0.5–1 mm` outside the bright PLI rim after every method: a contrast difference between the modalities (FA band vs retardance rim), not a registration error, which also limits edge-landmark accuracy. (5) The edge landmark L03 is mapped onto the same corpus callosum edge `3–4 mm` further along it by all methods, confirming the ambiguity of edge landmarks. | Contributor 2 |
| `2026-11-29` | Task 9: similarity metric driving the registration (`results/metrics/sample1_similarity_metrics_summary.csv`) | `project4.md` asks to evaluate cross-modal similarity measures; until Task 9 every registration optimized Mattes MI. The SimpleITK stages now accept Mattes MI (default), joint-histogram MI, Correlation and ANTS neighborhood correlation (`metric`, defaults unchanged). 10-seed jitter ensembles, median TRE on well-defined landmarks: Correlation gives the best and fully stable Affine (`0.55 mm` in 10/10 runs vs `1.26 mm` for Mattes MI) but a worse B-Spline (`1.10 mm`); ANTS neighborhood correlation gives Affine `0.75 mm` and the best B-Spline (`0.43 mm`, better than Mattes MI in 9/10 paired runs); joint-histogram MI improves the Affine (`0.90 mm`) but its B-Spline diverges (`>10 mm` in 10/10 runs: the optimizer step was tuned for Mattes MI, so this tests the setting rather than the metric). For SyN, CC is slightly better than mattes (`0.95` vs `1.02 mm`, 7/10) and meansquares is worse (`1.25 mm`). Interpretation: FA and retardance are both high in compact fiber bundles, so on this sample their intensity relation is close to monotonic / linear and correlation-type metrics work as well as or better than MI; MI stays the safer general cross-modal choice. Not applied to the defaults (would change Tasks 4A–8). | Contributor 2 |
| `2026-11-29` | Limitation: one 2D section, no cross-slice structure check | `project4.md` lists checking identifiable structures across registered slices. The MRI slab has 10 slices and the 17 PLI sections have different crops and are not stacked (Task 1 decision), so the POC registers MRI slice `z = 5` to PLI section `09` only. Every result (TRE, Dice, sensitivity, failure analysis) therefore describes one section; consistency across sections and through-plane misalignment (section angle, which 2D registration cannot correct) are untested. Extending the pipeline to further section / slice pairs is the next step beyond the POC. | Contributor 2 |

---

## 8. Results Summary (Task 9 Requirements Review)

### 8.1 `project4.md` requirements and where they are met

| `project4.md` requirement | Where | Status |
| :--- | :--- | :--- |
| Dataset exploration: subjects with MRI + PLI, dimensions, spacing, coverage, initial alignment | Task 1 (`01_explore`); initial misalignment: Identity TRE `2.9 mm` (Task 6), Identity panels (Task 8) | Done |
| Preprocessing into a common coordinate system | Task 2 (`02_preprocess`), centered 2D physical frame; Task 4B audit (109 checks) | Done |
| PLI subsampling / aggregation to MRI-compatible resolution; keep full-resolution PLI | Task 3 (`100x` / `50x` / `25x`, anti-aliased); full-resolution PLI used in Tasks 4A, 5, 8 | Done |
| Rigid and affine, then deformable registration if justified (ANTs / SimpleITK) | Task 4A (SimpleITK Rigid / Affine), Task 5 (SimpleITK B-Spline, ANTs SyN); justified by the remaining TRE after Affine | Done |
| Evaluate cross-modal similarity measures, not only raw intensity matching | Task 5 (results scored with MI, NMI, NCC, Mattes MI); Task 9 (registration driven by Mattes MI, joint-histogram MI, Correlation, local correlation; SyN mattes / CC / meansquares) | Done |
| Validation independent of the optimized measure: landmarks, TRE | Task 6 (7 landmarks, 2 raters, TRE per method) | Done (4 well-defined landmarks) |
| Boundary / interface distance metrics | Task 6 (Dice, HD95, ASSD of corpus callosum segmentations) | Done (HD95 not informative here) |
| Alignment of identifiable structures across registered slices | One section only (Section 7: single-section limitation) | Not possible in the POC |
| Sensitivity to subsampling resolution, initialization, registration settings | Task 7 (jitter ensembles: resolution, start pose, hyperparameters, candidate configuration) | Done |
| Side-by-side, overlay, checkerboard, contour visualization; successes, failures, uncertain regions | Task 8 (`08_visualize`, `results/figures/08_*.png`) | Done |
| Reproducible pipeline | `uv.lock`, `metadata_contract.json`, notebooks `01`–`09`; clean re-runs regenerate `data/` byte-identically, single-threaded runs are deterministic | Done (Affine run-to-run noise documented) |
| How subsampling affects alignment | Task 7 B: no consistent gain from `50x` / `25x`; MRI-matched `100x` recommended | Done |
| Which structures align reliably and where resolution / contrast limit accuracy | Section 8.2 | Done |

### 8.2 Which structures align reliably

TRE per landmark is the mean of both raters for the committed transforms (`results/metrics/sample1_tre.csv`); MRI voxel size `0.4 mm`, inter-rater landmark distance `~0.3 mm`.

| Structure | Evidence | Reliability |
| :--- | :--- | :--- |
| Corpus callosum body (bright band) | Dice `0.75` (Affine) – `0.80` (SyN); midline top edge L02 TRE `0.72` / `0.59` / `0.89 mm` (Affine / B-Spline / SyN) | Reliable to `~1 mm` (≈ 2 MRI voxels) |
| Compact dark spot in the upper-left tissue (L09) | TRE `0.21` / `0.27` / `0.85 mm` | Most reliable point; SyN moves it most |
| Tips of the dark loops (L05, L06) | TRE `0.64`–`1.42 mm`; the MRI dark band lies `0.5–1 mm` outside the bright PLI rim after every method (Task 8) | Moderate: limited by modality-specific contrast, not by the registration |
| Loop tops and the gap end (edge landmarks L03, L07, L08) | TRE `0.73`–`3.11 mm`; mapped points slide along the same edge (Task 8) | Uncertain: position along an edge is not identifiable |
| Lateral corpus callosum | Dim in FA (cut by the MRI segmentation threshold) while bright in PLI; caps Dice at `~0.8` | Uncertain: MRI contrast too low |
| Midline above the corpus callosum | Bright FA artifacts along the MRI midline; SyN pushes PLI tissue into the ventricle region | Uncertain; prefer B-Spline over SyN here |

### 8.3 Main conclusions and limitations

* **Recommended pipeline for this sample:** Rigid → Affine → B-Spline on the MRI-matched `100x` PLI, applied to full-resolution PLI; TRE `~0.5–0.8 mm` on well-defined landmarks. Task 7 / 9 settings that improve it further (32 histogram bins, 20 mm B-Spline spacing, correlation-type metrics) are documented but not applied to the defaults.
* **SyN** reaches the highest MI / Dice but a worse TRE and an irregular deformation: it fits texture rather than anatomy on this pair.
* **Robustness:** single runs are not representative (start-jitter spread up to `~0.9 mm` for the default Affine); the start pose must be within `~5°` / `~1 mm` to be safe.
* **Limitations:** one sample, one 2D section; 4 well-defined landmarks, primary rater = author of the registration code; intensity-derived segmentations; settings recommended in Tasks 7 / 9 were partly selected on the same landmarks they are scored on.

---

## 9. Potential Next Steps (Beyond the POC)

Not required by the POC or `project4.md`; each item addresses a limitation recorded in sections 7–8.

| Step | Why | Notes |
| :--- | :--- | :--- |
| Register further MRI slice / PLI section pairs and stack them | Enables the cross-section structure check from `project4.md` and tests whether section 09 is representative | Needs section-to-slice correspondence and handling of the different PLI crops; through-plane tilt may require a 3D or slice-to-volume approach |
| Add more samples from the Oxford Digital Brain Bank | All results come from one sample (`sample1`) | Reuse the contract-driven notebooks per `subject_id` |
| More landmarks and an independent expert rater | Only 4 well-defined landmarks; the primary rater also wrote the registration code | Would make TRE differences below `~0.3 mm` resolvable and remove the rater-bias limitation |
| Validate the Task 7 / 9 settings on held-out landmarks, then decide on new defaults | 32 histogram bins, 20 mm B-Spline spacing and correlation-type metrics improve TRE, but were partly selected on the evaluation landmarks | Changing the defaults alters the Task 4A–8 results, so do it in a separate, re-validated step |
| Retune the optimizer per similarity metric | Joint-histogram MI B-Spline diverged with step sizes tuned for Mattes MI (Task 9) | Per-metric learning rate / scales, then repeat the Task 9 comparison |
| Multi-start or MI-ranked selection for Rigid / Affine | Default Affine TRE varies `0.81–1.74 mm` with negligible start changes; wrong starts beyond `~5°` / `~1 mm` can fail | Run several jittered starts and keep the best by the optimized metric, or use the stable 32-bin setting |
| Single-threaded (or seeded) default registration | Multithreaded Affine noise (`~1e-8`) changes deformable results by `~0.01–0.1 mm` between clean runs | Bit-exact reproducibility at the cost of runtime |
| Independent anatomical segmentations | Overlap metrics use intensity-derived masks, which partly reward MI-style intensity matching | Manual or atlas-based corpus callosum / ventricle masks |
