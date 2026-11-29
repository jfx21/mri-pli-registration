# Data Source Specification (Oxford Digital Brain Bank)

This document specifies the exact input files required to run the pipeline. Due to file size constraints, raw imaging data is not stored in Git and must be downloaded directly from the source into `data/raw/` following the paths below.

## 1. Sample Identification

- **Portal:** Oxford Digital Brain Bank (`https://open.win.ox.ac.uk/DigitalBrainBank/`)
- **Collection / Dataset:** Digital Pathologist — `TBD` (e.g., *MND / Control Post-Mortem Cohort*)
- **Resource URL:** `TBD`
- **Subject / Case ID:** `TBD`
- **Anatomical Region:** Human *corpus callosum* (`TBD` — e.g., anterior / mid / posterior)
- **Download Date:** `YYYY-MM-DD`
- **Access Requirement:** Registration and acceptance of the ODBB Data Usage Agreement (DUA).

## 2. Required Files and Local Paths

| Modality / Channel | Source Filename | Local Path (relative to repo root) | File Size | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- |
| MRI (structural) | `TBD.nii.gz` | `data/raw/<subject_id>/mri/<mri_file>.nii.gz` | `TBD` | `TBD` |
| PLI — Transmittance | `TBD.tif` | `data/raw/<subject_id>/pli/<transmittance_file>.tif` | `TBD` | `TBD` |
| PLI — Retardance | `TBD.tif` | `data/raw/<subject_id>/pli/<retardance_file>.tif` | `TBD` | `TBD` |
| PLI — In-plane / FOM (optional) | `TBD.tif` | `data/raw/<subject_id>/pli/<orientation_file>.tif` | `TBD` | `TBD` |
| Metadata / Masks (optional) | `TBD` | `data/raw/<subject_id>/<meta_file>` | `TBD` | `TBD` |

## 3. Dataset Metadata (From Portal Documentation)

Physical parameters documented on the portal (particularly required for TIFF files missing resolution tags, passed via `--pli-spacing` in `src/01_explore.py`):

- **MRI Voxel Spacing (mm):** `TBD` (e.g., `0.25 x 0.25 x 0.25 mm`)
- **PLI Pixel Spacing (mm / µm):** `TBD` (e.g., `0.004 x 0.004 mm`, i.e., `4 µm/px`)
- **PLI Section Thickness (µm):** `TBD`
- **Orientation / Artifact Notes:** `TBD`

## 4. File Integrity Verification

Inspect the local directory layout and compute SHA-256 checksums to populate Section 2 or verify consistency across local copies:

```bash
ls -lh data/raw/<subject_id>/mri data/raw/<subject_id>/pli
sha256sum data/raw/<subject_id>/mri/* data/raw/<subject_id>/pli/*
```
