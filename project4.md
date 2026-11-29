# Project 4: Cross-Modal Brain Registration from MRI to Polarized Light Imaging (PLI)
**Project description**
**Objective.** Develop and evaluate a registration pipeline to align MRI brain images with higherresolution Polarized Light Imaging (PLI) data. The aim is to transfer anatomical information from
MRI to PLI while accounting for differences in spatial resolution, contrast, and tissue appearance.
The project will use data from the Oxford Digital Brain Bank, which provides access to human
brain imaging resources. Students should first investigate which subjects have both MRI and PLI
data available and determine the appropriate registration targets.

### Tasks
1. **Dataset exploration:** identify subjects with corresponding MRI and PLI data. Inspect image
dimensions, voxel spacing, anatomical coverage, and available metadata. Determine whether
the images are already approximately aligned or require substantial registration.
2. **Preprocessing and subsampling:** preprocess the MRI and PLI data and bring them into a
common coordinate system where possible. Because MRI generally has much lower spatial
resolution than PLI, investigate subsampling or aggregation of PLI data to an MRIcompatible resolution for registration and validation. Preserve the original high-resolution
PLI data for the final transformation and visualization.
3. **Registration pipeline:** implement a suitable MRI-to-PLI registration method, starting with
rigid and affine transformations and then exploring deformable registration if justified.
Consider tools such as ANTs or SimpleITK. Since MRI and PLI have different image
contrasts, evaluate cross-modal similarity measures rather than relying exclusively on raw
intensity matching.
4. **Registration validation:** investigate how to assess alignment independently of the
similarity measure optimized during registration. Possible approaches include:
- Comparing anatomical landmarks or manually identified corresponding points before
and after registration.
- Measuring landmark target registration error, where suitable landmarks are available.
- Comparing brain boundaries or tissue interfaces using distance-based metrics.
- Checking alignment of identifiable anatomical structures across registered slices.
- Performing sensitivity analyses to determine whether results change substantially
with subsampling resolution, initialization, or registration settings.
5. **Visualization and analysis:** display MRI and PLI images side by side and as overlays,
checkerboards, or contour plots. Document successful registrations, failure cases, and
anatomical regions where alignment remains uncertain.

### Expected outcomes
A reproducible cross-modal registration pipeline, quantitative and visual validation of registration
quality, and an analysis of how subsampling affects alignment. The project should establish which
anatomical structures can be aligned reliably and where resolution differences or modality-specific
contrast limit registration accuracy.

Dataset and resources
- Dataset: [Oxford Digital Brain Bank](https://open.oxcin.ox.ac.uk/DigitalBrainBank/#/) (take at least 1 sample of the human corpus callosus)
- Registration software: ANTs or SimpleITK or anything that works