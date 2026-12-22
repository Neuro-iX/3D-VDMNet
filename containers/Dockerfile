# 3D-VDMNet inference image.
#
# FastSurfer 2.2.0 (brain mask and bias-corrected T1), FreeSurfer mri_convert (from the
# FastSurfer image), FSL 6.0.7.22 (flirt, fslmaths, fslroi) and the vdmnet package with
# PyTorch 2.5.1 / CUDA 12.4. FastSurfer, FSL and vdmnet use separate environments.
#
# Build from the repository root:
#   docker build -f containers/Dockerfile -t vdmnet:1.0.0 .
# Image with the unit tests (runs pytest by default):
#   docker build -f containers/Dockerfile --target test -t vdmnet:1.0.0-test .
#
# The model checkpoint and the FreeSurfer licence are not part of the image; mount them
# at run time (see docs/containers.md).

# FastSurfer 2.2.0+9f37d02, the release used for all FastSurfer runs of the study.
ARG FASTSURFER_IMAGE=deepmi/fastsurfer:gpu-v2.2.0@sha256:a8ee7df7a6b79beb7ca5ac5a01ab0f396b55e26b5fe4c8749244a6ce091b8f2f
ARG MICROMAMBA_IMAGE=mambaorg/micromamba:2.0.5-ubuntu22.04@sha256:b0fb4104d4c08e57567f3dbe68ae6b4babe04160f0dbed21e9fb606411e086bd


FROM ${MICROMAMBA_IMAGE} AS envs
USER root
# FSL: only the packages needed by flirt, fslmaths and fslroi.
COPY containers/fsl-6.0.7.22.lock /tmp/build/
RUN micromamba create -y -p /opt/fsl -f /tmp/build/fsl-6.0.7.22.lock \
 && echo "6.0.7.22" > /opt/fsl/etc/fslversion \
 && micromamba clean -a -y
# vdmnet: Python 3.12 with pinned wheels.
COPY containers/requirements.txt /tmp/build/
RUN micromamba create -y -p /opt/vdmnet -c conda-forge --override-channels python=3.12.4 pip=24.0 \
 && /opt/vdmnet/bin/pip install --no-cache-dir -r /tmp/build/requirements.txt \
 && micromamba clean -a -y
COPY pyproject.toml README.md /tmp/build/src/
COPY src /tmp/build/src/src
# -I: ignore PYTHONPATH, which the FastSurfer image sets for its own Python.
RUN /opt/vdmnet/bin/pip install --no-cache-dir --no-deps /tmp/build/src \
 && sed -i '1s|$| -I|' /opt/vdmnet/bin/vdmnet \
 && find /opt/vdmnet /opt/fsl -name "__pycache__" -prune -exec rm -rf {} + \
 && rm -rf /tmp/build


FROM ${FASTSURFER_IMAGE} AS base
COPY --from=envs /opt/fsl /opt/fsl
COPY --from=envs /opt/vdmnet /opt/vdmnet

# Only the three FSL tools go on PATH: the FSL and vdmnet environments contain their own
# Python, which must not replace the FastSurfer one (/venv) used by run_fastsurfer.sh.
RUN ln -s /opt/fsl/bin/flirt /opt/fsl/bin/fslmaths /opt/fsl/bin/fslroi /usr/local/bin/ \
 && ln -s /opt/vdmnet/bin/vdmnet /usr/local/bin/vdmnet \
 && useradd --uid 1000 --create-home --shell /bin/bash vdmnet \
 && mkdir -p /input /output /weights /license \
 && chmod 1777 /tmp

ENV FSLDIR=/opt/fsl \
    FSLOUTPUTTYPE=NIFTI_GZ \
    VDMNET_WEIGHTS=/weights/best_model.pth \
    FS_LICENSE=/license/license.txt \
    HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1

LABEL org.opencontainers.image.title="vdmnet" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.ref.name="vdmnet" \
      org.opencontainers.image.source="https://github.com/Neuro-iX/3D-VDMNet" \
      org.opencontainers.image.licenses="NOASSERTION"

USER vdmnet
WORKDIR /tmp
ENTRYPOINT ["vdmnet"]
CMD ["--help"]


# Unit tests on top of the runtime image.
FROM base AS test
USER root
COPY containers/requirements-test.txt /tmp/requirements-test.txt
COPY tests /opt/vdmnet-tests
RUN /opt/vdmnet/bin/pip install --no-cache-dir -r /tmp/requirements-test.txt \
 && find /opt/vdmnet -name "__pycache__" -prune -exec rm -rf {} + \
 && rm /tmp/requirements-test.txt \
 && chmod -R a+rX /opt/vdmnet-tests
USER vdmnet
ENTRYPOINT ["/opt/vdmnet/bin/python", "-I", "-m", "pytest", "-p", "no:cacheprovider"]
CMD ["/opt/vdmnet-tests"]


# Production image (default target).
FROM base AS runtime
