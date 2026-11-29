# Data Source Specification (Oxford Digital Brain Bank)

This document specifies the exact input files required to reproduce the pipeline. Raw imaging data is excluded from Git via `.gitignore` and must be downloaded directly from the Oxford Digital Brain Bank into `data/raw/sample1/`.

## 1. Sample Identification

- **Portal:** Oxford Digital Brain Bank (`https://open.oxcin.ox.ac.uk/DigitalBrainBank/`)
- **Collection / Dataset:** Digital Anatomist — *Human Callosum MRI-PLI-Histology* (Mollink et al., *NeuroImage*, 2017; DOI: `10.1016/j.neuroimage.2017.06.001`)
- **Subject / Case ID:** `sample1` (`Sample1`)
- **Anatomical Region:** Human *corpus callosum* (coronal tissue block)
- **Download Date:** `2026-11-29`
- **Access Requirement:** Direct download from the Oxford Digital Brain Bank portal (after accepting terms of use, if prompted).

## 2. Source Archives and Extraction

Download only the following three files from the dataset repository (skip `Histology`, `Dispersion`, `Sample2`, and `Sample3` for the baseline pipeline):

1. `README.txt`
2. `Sample1_MRI.tar.gz`
3. `Sample1_PLI.tar.gz`

Extract into `data/raw/sample1/` so that the top-level `MRI/` and `PLI/` directories match the paths expected by `metadata_contract.json`:

```bash
mkdir -p data/raw/sample1
cp ~/Downloads/README.txt data/raw/sample1/README.txt
tar -xzf ~/Downloads/Sample1_MRI.tar.gz -C data/raw/sample1
tar -xzf ~/Downloads/Sample1_PLI.tar.gz -C data/raw/sample1
```

## 3. Primary Files Used by the Pipeline

| Modality / Channel | Role | Local Path (relative to repo root) | Dimensions / Type | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- |
| MRI — `dti_FA` | Primary registration reference | `data/raw/sample1/MRI/DiffusionTensor/dti_FA.nii.gz` | `128 x 96 x 10` (`float32`) | `c994b7cc40232707fe53dd7dc1686e3400db6987e1d57255221708f190542a0a` |
| MRI — `dti_S0` | Secondary structural contrast | `data/raw/sample1/MRI/DiffusionTensor/dti_S0.nii.gz` | `128 x 96 x 10` (`float32`) | `d1efb209af1296ddc9a240c897eda71b8eea4c29761b5bdfda63c6f030a33dfc` |
| MRI — Tissue Mask | Background masking & validation | `data/raw/sample1/MRI/DiffusionTensor/nodif_brain_mask.nii.gz` | `128 x 96 x 10` (`float32`) | `264c8e63e9f093f98b93d75512ae660bb3e9a4f9570eef16e7e08fa37a46972c` |
| PLI — `Retardance_09` | Primary registration moving image | `data/raw/sample1/PLI/Retardance/Retardance_09.tif` | `6311 x 10512` (`uint8`) | `10d796c225fea9d29356c2137e283f4936fb122b75730ec57a2e6bbad7587adb` |
| PLI — `Transmittance_09` | Secondary cross-modal channel | `data/raw/sample1/PLI/Transmittance/Transmittance_09.tif` | `6311 x 10512` (`uint8`) | `04abd842b0ee4ea0d1d671b27cf21af08a3d89671731324a0a2cc5f455d9bf4f` |
| PLI — `FOM_HSV_09` | Visualization (Task 8, optional) | `data/raw/sample1/PLI/FOM_HSV/FOM_HSV_09.tif` | Section `09/17` | `N/A (optional)` |
| Dataset Documentation | Original study metadata | `data/raw/sample1/README.txt` | Text | `f3f384ea04a4a395e798107128f2a1811be3044157cfcf381d017033d9cb0bc1` |

## 4. Dataset Metadata and Known Quirks

- **MRI Voxel Spacing:** `0.4 x 0.4 x 0.4 mm` (orientation `SAL`, 10 coronal slices along axis 2, total thickness `4.0 mm`).
- **PLI Pixel Spacing:** `0.004 x 0.004 mm` (`4 µm/px`, per Mollink et al., 2017).
  - **Important:** The raw `.tif` files contain a default `72 DPI` resolution tag (`0.352778 mm/px`), which is non-physical and must be overridden to `[0.004, 0.004] mm` during exploration and preprocessing.
- **MRI/PLI Scale Ratio:** Exact `100:1` (`0.4 mm / 0.004 mm`).
- **Axis Order Convention:** PLI dimensions `6311 x 10512` correspond to `(rows, cols)` in NumPy/TIFF (`height x width`), whereas SimpleITK reports `(size_x, size_y)` as `(10512, 6311)`.
- **Stack Geometry:** PLI contains 17 sections (`01`–`17`) with varying crop sizes (`6025..7009 x 10323..11260`); the pipeline aligns middle section `09` to MRI slice `z = 5`.
- **Orientation & Artifacts:**
  - Rotating MRI slice `z = 5` by `np.rot90` aligns its anatomical orientation with raw PLI (no mirror flip required).
  - `dti_FA` contains edge estimation noise above `1.0` (max `~1.225`) and requires masking with `nodif_brain_mask.nii.gz` plus clipping to `[0, 1]`.
  - `Transmittance_09` contains black rectangular stitching borders on a white background; `Retardance_09` has a clean dark background and is used as the primary registration channel.

## 5. File Integrity Verification

Compute SHA-256 checksums to populate the table above or verify local copies (macOS / Linux):

```bash
shasum -a 256 \
  data/raw/sample1/MRI/DiffusionTensor/dti_FA.nii.gz \
  data/raw/sample1/MRI/DiffusionTensor/dti_S0.nii.gz \
  data/raw/sample1/MRI/DiffusionTensor/nodif_brain_mask.nii.gz \
  data/raw/sample1/PLI/Retardance/Retardance_09.tif \
  data/raw/sample1/PLI/Transmittance/Transmittance_09.tif \
  data/raw/sample1/README.txt
```