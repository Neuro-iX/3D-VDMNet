# Third-party notices

Components listed here are not covered by the licences of 3D-VDMNet (Apache License 2.0 for the
code, CC BY 4.0 for the model weights) and remain subject to their own terms.

## Reference grid in the GitHub repository

The reference grid included in the `vdmnet` package is based on the spatial dimensions, voxel spacing and affine of the NIMH Healthy Volunteers dataset (OpenNeuro ds004215, version 1.0.0).

The distributed grid contains zero-valued voxels and no participant image intensities. The dataset description of version 1.0.0 identifies the original dataset as CC0 1.0.

## Dataset references

The datasets must be obtained from their original sources under their respective terms. The links below identify the datasets. Publication DOIs refer to the accompanying papers.

### Development datasets

- **NIMH Healthy Volunteers** · [OpenNeuro ds004215](https://openneuro.org/datasets/ds004215)  
  Nugent AC et al. The NIMH intramural healthy volunteer dataset: A comprehensive MEG, MRI, and behavioral resource. *Scientific Data* 9, 518 (2022). [10.1038/s41597-022-01623-9](https://doi.org/10.1038/s41597-022-01623-9).

- **QTAB** · [OpenNeuro ds004146](https://openneuro.org/datasets/ds004146)  
  Strike LT et al. The Queensland Twin Adolescent Brain Project, a longitudinal study of adolescent brain development. *Scientific Data* 10, 195 (2023). [10.1038/s41597-023-02038-w](https://doi.org/10.1038/s41597-023-02038-w).

- **Hearing Loss Connectome** · [OpenNeuro ds005026](https://openneuro.org/datasets/ds005026)  
  Ponticorvo S and Esposito F. Hearing Loss Connectome. OpenNeuro. Dataset DOI [10.18112/openneuro.ds005026.v1.0.0](https://doi.org/10.18112/openneuro.ds005026.v1.0.0).

- **Upper Limb Dystonia** · [OpenNeuro ds006395](https://openneuro.org/datasets/ds006395)  
  de Faria DD et al. Upper Limb Dystonia, Cervical Dystonia and Healthy Controls Dataset. OpenNeuro.

### External evaluation datasets

- **CS-DSI** · [OpenNeuro ds004737](https://openneuro.org/datasets/ds004737)  
  Radhakrishnan H et al. A practical evaluation of measures derived from compressed sensing diffusion spectrum imaging. *Human Brain Mapping* 45, e26580 (2024). [10.1002/hbm.26580](https://doi.org/10.1002/hbm.26580).

- **Age-ility** · [NITRC](https://www.nitrc.org/frs/?group_id=911)  
  Karayanidis F et al. The Age-ility Project (Phase 1): Structural and functional imaging and electrophysiological data repository. *NeuroImage* 124, 1137–1142 (2016). [10.1016/j.neuroimage.2015.04.047](https://doi.org/10.1016/j.neuroimage.2015.04.047).

- **MASSIVE** · [MASSIVE dataset](https://www.massive-data.org/)  
  Froeling M et al. “MASSIVE” brain dataset: Multiple acquisitions for standardization of structural imaging validation and evaluation. *Magnetic Resonance in Medicine* 77, 1797–1809 (2017). [10.1002/mrm.26259](https://doi.org/10.1002/mrm.26259).

## Preprocessing software

| Software | Version | Reference |
|---|---|---|
| FastSurfer | 2.2.0 | Henschel et al. (2020). [FastSurfer](https://doi.org/10.1016/j.neuroimage.2020.117012). *NeuroImage* 219, 117012. |
| FastSurferVINN | Included in FastSurfer | Henschel et al. (2022). [FastSurferVINN](https://doi.org/10.1016/j.neuroimage.2022.118933). *NeuroImage* 251, 118933. |
| FreeSurfer (`mri_convert`) | 7.4.1 | Fischl (2012). [FreeSurfer](https://doi.org/10.1016/j.neuroimage.2012.01.021). *NeuroImage* 62, 774–781. |
| FSL | 6.0.7.22 | Jenkinson et al. (2012). [FSL](https://doi.org/10.1016/j.neuroimage.2011.09.015). *NeuroImage* 62, 782–790. |

## Container image

The following table lists the main components of the container image built from the Dockerfile provided in the 3D-VDMNet repository. No prebuilt container image is distributed. Review the terms of each component before redistributing a built image.

| Component | Version | Licence |
|---|---|---|
| FastSurfer (base image `deepmi/fastsurfer:gpu-v2.2.0`) | 2.2.0 | Apache License 2.0 (`/fastsurfer/LICENSE`) |
| FreeSurfer components of the FastSurfer image, including `mri_convert` | 7.4.1 | FreeSurfer Software License; use requires a FreeSurfer licence file, which is not included |
| FSL and its conda dependencies | 6.0.7.22 | FSL licence, non-commercial use only (`/opt/fsl/LICENCE.FSL`); dependencies under their own licences |
| Python | 3.12.4 | Python Software Foundation License |
| PyTorch | 2.5.1 | BSD-3-Clause |
| Triton | 3.1.0 | MIT |
| NVIDIA CUDA libraries (cuBLAS, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, NCCL, NVRTC, nvJitLink, NVTX, CUPTI, CUDA runtime) | CUDA 12.4, cuDNN 9.1.0.70 | NVIDIA proprietary licences distributed with the packages |
| NumPy | 1.26.4 | BSD-3-Clause |
| NiBabel | 5.2.1 | MIT |
| Click | 8.1.7 | BSD-3-Clause |
| platformdirs | 3.10.0 | MIT |
| filelock, pip, setuptools, wheel | 3.29.0, 24.0, 72.1.0, 0.48.0 | MIT |
| fsspec, Jinja2, MarkupSafe, NetworkX, mpmath, SymPy | 2026.4.0, 3.1.4, 2.1.3, 3.6.1, 1.3.0, 1.13.1 | BSD |
| packaging | 24.1 | Apache-2.0 or BSD-2-Clause |
| typing_extensions | 4.15.0 | PSF-2.0 |

The test image additionally contains pytest 8.3.4, iniconfig 2.0.0 and pluggy 1.5.0 (MIT).

## Research scripts

The research scripts call external software that is not included here, among them FSL
(TOPUP, EDDY, DTIFIT), FreeSurfer, FastSurfer, Synb0-DisCo, ANTs and MONAI. Their use is subject
to the respective licences.

The study used [Synb0-DisCo](https://github.com/MASILab/Synb0-DISCO) as a comparison method.

- Schilling KG et al. (2019). [Synthesized b0 for diffusion distortion correction (Synb0-DisCo)](https://doi.org/10.1016/j.mri.2019.05.008). *Magnetic Resonance Imaging* 64, 62–70.
- Schilling KG et al. (2020). [Distortion correction of diffusion weighted MRI without reverse phase-encoding scans or field-maps](https://doi.org/10.1371/journal.pone.0236418). *PLOS ONE* 15, e0236418.
