## Docker and Apptainer

The container image includes FastSurfer 2.2.0, FreeSurfer `mri_convert` 7.4.1, FSL 6.0.7.22
(`flirt`, `fslmaths`, `fslroi`) and `vdmnet` with PyTorch 2.5.1 (CUDA 12.4). It is built from
this repository; no prebuilt image is distributed. The build downloads the FastSurfer image,
the FSL packages and the Python wheels (about 12 GB in total):

```bash
docker build -f containers/Dockerfile -t vdmnet:1.0.0 .
```

The unit tests are not part of this image. To run them in a container, build the `test` target:

```bash
docker build -f containers/Dockerfile --target test -t vdmnet:1.0.0-test .
docker run --rm vdmnet:1.0.0-test
```

The model checkpoint and the FreeSurfer licence are not part of the image. They are mounted at
run time, together with a read-only input directory and a writable output directory. The
examples below use this layout:

```bash
SUBJ=$PWD/sub-01                       # b0.nii.gz and T1.nii.gz
OUT=$PWD/results
WEIGHTS=$PWD/model_weights             # contains best_model.pth
FS_LICENSE_FILE=$HOME/freesurfer/license.txt
mkdir -p "$OUT"
```

Docker on the CPU:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
    -v "$SUBJ":/input:ro \
    -v "$OUT":/output \
    -v "$WEIGHTS":/weights:ro \
    -v "$FS_LICENSE_FILE":/license/license.txt:ro \
    vdmnet:1.0.0 predict --b0 /input/b0.nii.gz --t1 /input/T1.nii.gz \
    --mask-dilation 18 --device cpu --out /output/sub-01
```

Docker on the GPU (requires the NVIDIA Container Toolkit; this command has not been tested):

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    -v "$SUBJ":/input:ro \
    -v "$OUT":/output \
    -v "$WEIGHTS":/weights:ro \
    -v "$FS_LICENSE_FILE":/license/license.txt:ro \
    vdmnet:1.0.0 predict --b0 /input/b0.nii.gz --t1 /input/T1.nii.gz \
    --mask-dilation 18 --device cuda --out /output/sub-01
```

Apptainer on the GPU, for HPC systems:

```bash
apptainer build vdmnet_1.0.0.sif docker-daemon://vdmnet:1.0.0
apptainer run --nv --cleanenv --containall \
    -B "$SUBJ":/input:ro \
    -B "$OUT":/output \
    -B "$WEIGHTS":/weights:ro \
    -B "$FS_LICENSE_FILE":/license/license.txt:ro \
    vdmnet_1.0.0.sif predict --b0 /input/b0.nii.gz --t1 /input/T1.nii.gz \
    --mask-dilation 18 --device cuda --out /output/sub-01
```

The other commands (`preprocess`, `infer`,
`check-env`) are used in the same way. On a machine without Docker, build the image elsewhere,
save it with `docker save vdmnet:1.0.0 -o vdmnet_1.0.0.tar`, and build the Apptainer image from
`docker-archive://vdmnet_1.0.0.tar`.

Tested on Linux with an NVIDIA RTX A6000. With Apptainer on the GPU, `predict` from the raw b0
and T1 reproduced the outputs of the original implementation exactly for two Age-ility subjects;
for the other datasets, the preprocessing was checked from the stored FastSurfer outputs, and a
complete run from the raw images was not performed for CS-DSI. Docker was tested on the CPU;
Docker on the GPU has not been tested.

The image contains third-party software under its own licences: FastSurfer (Apache 2.0),
FreeSurfer (FreeSurfer Software License), FSL (non-commercial use only), PyTorch (BSD) and
NVIDIA CUDA libraries (NVIDIA licence). See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)
and review these licences before redistributing a built image.
