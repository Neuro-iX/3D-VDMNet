# 3D-VDMNet

Official implementation of *3D-VDMNet: Multi-Cohort Anatomy-Guided Learning for Single Phase-Encoding Diffusion MRI Distortion Correction*.

3D-VDMNet estimates susceptibility-induced distortions in diffusion MRI using a single phase-encoding b0 image and a T1-weighted anatomical image, without requiring a reverse phase-encoding acquisition.

The software is intended for research use only.

![Network architecture, b0 correction and training losses from Figure 1 of the manuscript](docs/architecture.png)

## Quick start

After [installation](#installation), [select a b0 image](#selecting-the-input-b0-image) and make sure the [model weights](#model-weights) are available.

```bash
vdmnet predict --b0 b0.nii.gz --t1 T1.nii.gz --mask-dilation 18 \
    --fs-license license.txt --out results/
```

This command preprocesses the images, predicts the voxel displacement map (VDM) and corrects the b0. Add `--fieldmap` to save a field map in Hz. The example uses 18 dilation steps. Choose a value for your dataset by [checking the mask in FSLeyes](#preprocessing-and-visual-quality-control). There is no default.

## Overview

The model was trained on four datasets: NIMH Healthy Volunteers, QTAB, Hearing Loss Connectome, and Upper Limb Dystonia. Network inputs and predictions are defined on a common reference grid derived from the NIMH dataset.

**Packaged inference workflow**

```mermaid
flowchart TD
    A["Distorted b0 and T1-weighted image"] --> B["Resampling, registration and masking"]
    B --> C["3D-VDMNet"]
    C --> D["Predicted VDM (mm)"]
    D --> E["Warping and Jacobian intensity correction"]
    B -->|Distorted b0 on the reference grid| E
    E --> F["Corrected b0"]
```

The network predicts only the VDM along the phase-encoding axis. Both the VDM and the corrected b0 contribute to the training loss.

## Installation

Linux and Python 3.12 are required, together with the following tools:

| Tool | Version used for validation | Purpose |
|---|---|---|
| FSL (`flirt`, `fslroi`, `fslmaths`) | 6.0.7.22 | resampling, registration, masks, field-map conversion |
| FastSurfer | 2.2.0 | brain mask and bias-corrected T1 (`--seg_only`) |
| FreeSurfer `mri_convert` | 7.4.1 | `.mgz` to NIfTI conversion |
| NVIDIA GPU (recommended) | RTX A6000 | FastSurfer segmentation and network inference |

Preprocessing requires a [FreeSurfer licence](https://surfer.nmr.mgh.harvard.edu/registration.html) for `mri_convert`. Pass the file with `--fs-license FILE` or set `FS_LICENSE`.

```bash
git clone https://github.com/Neuro-iX/3D-VDMNet.git
cd 3D-VDMNet
python3.12 -m venv .venv
source .venv/bin/activate
pip install .
```

The package pins PyTorch 2.5.1, NumPy 1.26.4, NiBabel 5.2.1, Click 8.1.7 and platformdirs 3.10.0. GPU validation used the CUDA 12.4 build of PyTorch. Use an NVIDIA driver compatible with your PyTorch build.

For a CPU-only installation, run the following commands in the activated environment in place of `pip install .` above:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install .
```

FastSurfer can be a native installation (`FASTSURFER_HOME`, or `run_fastsurfer.sh` on `PATH`)
or an Apptainer image (`VDMNET_FASTSURFER_SIF=/path/to/fastsurfer-gpu.sif`). The container
described in [Docker and Apptainer](#docker-and-apptainer) includes all tools.

`vdmnet check-env` reports the versions found and whether the reference grid, the checkpoint
and a FreeSurfer licence are available.

## Model weights

After installation, run this once from the repository root to verify and cache the pretrained model:

```bash
vdmnet download-model --from-file model_weights/best_model.pth
```

If you downloaded `checkpoints.zip` from [Zenodo](https://doi.org/10.5281/zenodo.25541573), use the ZIP file in place of `model_weights/best_model.pth`.

## Preparing the inputs

### Selecting the input b0 image

All images were resampled to a common reference grid defined using the NIMH dataset. For NIMH,
both AP and PA acquisitions were available, and the b0 images exhibiting stretching were
selected. The same selection criterion was applied to the other datasets through visual
inspection in FSLeyes.

The input b0 should therefore be selected based on the observed stretching distortion rather
than its AP or PA label. Depending on the dataset and its acquisition conventions, the selected
image may be labelled AP or PA.

This selection is performed manually by the user. The software does not automatically select
the phase-encoding polarity or classify distortion patterns.

Use a single 3D b0 image in LAS or RAS orientation. To extract the first volume of a 4D series **if it is a b0**, run:

```bash
fslroi dwi.nii.gz b0.nii.gz 0 1
```

### T1-weighted image

One 3D T1-weighted image of the same subject. It is processed with FastSurfer
(`--parallel --3T --seg_only`) and rigidly registered to the b0.

## Preprocessing and visual quality control

```bash
vdmnet preprocess --b0 b0.nii.gz --t1 T1.nii.gz --mask-dilation 18 --fs-license license.txt --out preprocessed/
# Inspect registration and masks using preprocessed/qc/fsleyes_command.txt.
# Repeat only if the mask needs adjustment.
vdmnet preprocess --b0 b0.nii.gz --t1 T1.nii.gz --mask-dilation 16 --fs-license license.txt --out preprocessed/
vdmnet infer --preproc preprocessed/ --out results/
```

`--mask-dilation N` is required and has no default. It is the number of `fslmaths -dilM`
operations applied to the FastSurfer brain mask (in T1 space) before the mask is transferred to
the b0. The VDM is predicted inside this dilated mask. Choose N so that the dilated mask covers
the whole brain, including the regions displaced by the distortion, without including much
background. In the study, N was chosen per dataset by visual inspection: NIMH 18, QTAB 15,
Hearing Loss 18, Upper Limb 22, CS-DSI 14, Age-ility 20, MASSIVE 10.

In FSLeyes, check that the T1 is aligned with the b0 apart from the distortion, and that the
dilated mask covers the brain as described above.

When `preprocess` is run again with another `--mask-dilation`, the FastSurfer, registration and
brain-mask results are reused and only the dilated mask and the masked inputs are recomputed. A
step is reused only if its inputs, settings and tool versions are unchanged and its outputs are
intact (SHA-256). `vdmnet infer` refuses incomplete or modified preprocessing directories.
`predict` runs the same steps as `preprocess` followed by `infer` and writes the preprocessing
files to `results/preprocessing/`.

| File | Content |
|---|---|
| `01_b0/b0_nimhgrid.nii.gz` | distorted b0 on the NIMH grid |
| `02_fastsurfer/` | FastSurfer output; `orig_nu.nii.gz` and `mask.nii.gz` in T1 space |
| `03_registration/t1_in_b0.nii.gz` | T1 rigidly registered to the b0 (`t1_to_b0.mat`) |
| `04_masks/brainmask_b0.nii.gz` | brain mask on the b0 grid |
| `04_masks/brainmask_dil_b0.nii.gz` | dilated brain mask on the b0 grid |
| `05_masked/` | masked b0 and T1 (network inputs) |
| `qc/fsleyes_command.txt` | FSLeyes command for visual inspection |
| `vdmnet_preproc.json` | inputs, checksums, tool versions, commands, dilation |

## Inference and outputs

| File | Content |
|---|---|
| `vdm_mm.nii.gz` | VDM in mm along the phase-encoding axis (network output) |
| `b0_corrected.nii.gz` | b0 warped with the VDM and multiplied by the Jacobian of the warp, within the brain mask |
| `fieldmap_hz.nii.gz` | with `--fieldmap`: field map in Hz for FSL EDDY |
| `vdmnet_run.json` | software versions, checkpoint checksum, device and GPU settings, normalisation, dilation, available phase-encoding metadata, reference grid, input and output checksums |

<details>
<summary>Python example (set FS_LICENSE first)</summary>

```python
import vdmnet

vdmnet.preprocess(b0="b0.nii.gz", t1="T1.nii.gz", mask_dilation=18, out_dir="preprocessed/")
result = vdmnet.infer(preproc_dir="preprocessed/", out_dir="results/", fieldmap=True)
print(result.vdm_mm, result.b0_corrected, result.fieldmap_hz)
```

</details>

Output images are on the NIMH grid (128 × 128 × 80 voxels, 1.8125 × 1.8125 × 2.0 mm, LAS).

The optional Hz map is derived from the predicted VDM after inference for downstream use with FSL EDDY. The network does not predict it and it plays no part in the training loss. The conversion uses the study’s fixed NIMH readout time and voxel spacing (VDM in mm divided by 0.07314525). It does not account for differences in readout time across acquisitions. `vdmnet` does not run EDDY. See the [study scripts](downstream/eddy_dtifit/) for dataset-specific acquisition parameters.

### CPU and GPU

A GPU is recommended. The `--device` option controls 3D-VDMNet inference. FastSurfer selects its execution device independently. In our tests, CPU and GPU predictions were closer when both used the same preprocessed inputs. Running the full pipeline on the CPU produced larger VDM differences because FastSurfer generated slightly different masks.

## Docker and Apptainer

Build the image from the repository root. Mount the checkpoint and FreeSurfer licence at run time.

```bash
docker build -f containers/Dockerfile -t vdmnet:1.0.0 .
```

See the [container guide](docs/containers.md) for Docker CPU and Apptainer GPU commands.

## Research code and datasets

The repository includes the following research scripts.

```text
preprocessing/{internal,external}/<cohort>/   input preparation, topup fields, reference VDMs
training/train_and_evaluate.py                HDF5 construction, model, training, internal test evaluation
inference/<cohort>/                           external-dataset inference
ablation/{loss_terms,t1_guidance}/            ablation studies
baselines/synb0/                              Synb0-DisCo comparison
evaluation/, downstream/eddy_dtifit/, visualization/
```

Obtain imaging data from the original sources.

| Dataset | Source | Role | Original split (train/val/test) |
|---|---|---|---|
| NIMH Healthy Volunteers | OpenNeuro ds004215 | development, reference grid | 70/10/10 |
| QTAB | OpenNeuro ds004146 | development | 70/10/10 |
| Hearing Loss Connectome | OpenNeuro ds005026 | development | 62/10/10 |
| Upper Limb Dystonia | OpenNeuro ds006395 | development | 70/10/10 |
| CS-DSI | OpenNeuro ds004737 | external test | –/–/20 |
| Age-ility | [Karayanidis et al. (2016)](https://doi.org/10.1016/j.neuroimage.2015.04.047) | external test | –/–/131 |
| MASSIVE | [Froeling et al. (2017)](https://doi.org/10.1002/mrm.26259) | external test | –/–/18 sessions of one participant |

The original splits for the four development datasets are available in `dataset_splits.csv` on [Zenodo](https://doi.org/10.5281/zenodo.25541573). See `training.yaml` in `configs.zip` for how each split was used.

All eligible external acquisitions were used for inference. For MASSIVE, inference covered 18 sessions of one participant. The EDDY and DTIFIT analyses used sessions 1–8.

## Citation

If you use 3D-VDMNet, please cite the software (see [CITATION.cff](CITATION.cff)) and the
pretrained model archived on Zenodo (https://doi.org/10.5281/zenodo.25541573).
Citation details for the associated paper will be added on publication.

## Acknowledgments

This research was enabled in part by the Canada Research Chairs Program, the
Canada Foundation for Innovation, Calcul Québec and the Digital Research Alliance of Canada.
We thank the investigators and participants of the NIMH Healthy Volunteers, QTAB, Hearing Loss
Connectome, Upper Limb Dystonia, CS-DSI, Age-ility and MASSIVE studies. This work uses FSL,
FastSurfer, FreeSurfer, Synb0-DisCo, PyTorch and MONAI; please follow their licences and
citation requirements.

## License

The source code is licensed under the [Apache License 2.0](LICENSE). The pretrained weights
(`model_weights/best_model.pth` and the Zenodo model archive) are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see
[model_weights/LICENSE.md](model_weights/LICENSE.md)). Third-party components keep their own
licences (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), and the datasets are subject to
the terms of their sources.
