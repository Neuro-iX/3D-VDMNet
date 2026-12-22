# Changelog

## 1.0.0 (2026-12-22)

Initial release of 3D-VDMNet.

### Added

- Command-line and Python interfaces for preprocessing, inference and end-to-end distortion correction.
- Pretrained 3D-VDMNet model used in the associated study.
- Voxel displacement map estimation and b0 correction with Jacobian intensity modulation.
- Optional field map generation for FSL EDDY.
- User-configurable mask dilation and visual quality control with FSLeyes.
- Model weight installation from Zenodo or a local checkpoint, with SHA-256 verification.
- Built-in NIMH reference grid.
- Preprocessing cache and automatic recording of processing parameters.
- Container support for Docker and Apptainer.
- Research scripts for training, evaluation, ablation studies, baseline comparisons and downstream diffusion MRI analysis.
