"""Shared pipeline behind ``vdmnet predict``, ``preprocess`` and ``infer``.

    distorted b0 + T1
      -> preprocessing: NIMH grid, FastSurfer, registration, masks      (preprocess)
      -> 99th-percentile intensity normalisation
      -> 3D-VDMNet -> VDM in mm                                         (network output)
      -> warping and Jacobian intensity correction -> corrected b0
      -> optional: field map in Hz for FSL EDDY
"""
from __future__ import annotations

import datetime as _dt
import platform
from dataclasses import dataclass
from pathlib import Path

from . import io as vio
from . import preprocessing as pp
from ._version import __version__
from .fieldmap import SCALE_STRING, eddy_acqp_lines, make_fieldmap
from .historical.normalization import NORMALIZATION_NAME, build_network_inputs, subject_norm_stats
from .inference import configure_torch, geometry_from, run, save_volume
from .tools import ToolError, ToolRunner

RUN_JSON = "vdmnet_run.json"
VDM = "vdm_mm.nii.gz"
B0C = "b0_corrected.nii.gz"
HZ = "fieldmap_hz.nii.gz"
PREPROC_SUBDIR = "preprocessing"

OUTPUT_ROLES = {
    VDM: "Predicted voxel displacement map in mm along the phase-encoding axis (network output).",
    B0C: "Corrected b0: the distorted b0 warped with the predicted VDM and multiplied by its "
         "Jacobian, within the brain mask.",
    HZ: f"Field map in Hz for FSL EDDY, VDM / {SCALE_STRING}. The NIMH readout time and voxel "
        "size are used for every dataset, so this is not a calibrated field map of the "
        "acquisition.",
}


@dataclass
class InferenceResult:
    out_dir: Path
    vdm_mm: Path
    b0_corrected: Path
    fieldmap_hz: Path | None
    run_record: dict


def preprocess(b0, t1, mask_dilation: int, out_dir, fs_license=None,
               reference_grid=None, fastsurfer_dir=None, verbose: bool = False) -> pp.PreprocessResult:
    """Preprocess one b0 and T1 (``vdmnet preprocess``)."""
    return pp.run_preprocessing(b0, t1, mask_dilation, out_dir, fs_license=fs_license,
                                reference_grid=reference_grid,
                                fastsurfer_dir=fastsurfer_dir, runner=ToolRunner(verbose))


def infer(preproc_dir, out_dir, device: str = "auto", weights=None, deterministic: bool = False,
          fieldmap: bool = False, verbose: bool = False, *,
          _cudnn_benchmark: bool = False) -> InferenceResult:
    """Predict the VDM and correct the b0 from a preprocessing directory (``vdmnet infer``).

    ``fieldmap=True`` also writes the field map in Hz (requires FSL).
    ``_cudnn_benchmark`` reproduces the cuDNN setting of the original in-domain test run and
    is meant for regression comparisons only.
    """
    import nibabel as nib
    import numpy as np
    import torch

    from .weights import load_model

    pre = Path(preproc_dir).resolve()
    manifest = pp.verify_for_inference(pre)
    f = {k: pre / v for k, v in pp.NETWORK_INPUTS.items()}
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in (VDM, B0C, HZ, RUN_JSON):              # never leave outputs of an earlier run
        (out / name).unlink(missing_ok=True)

    dev = configure_torch(device, deterministic, cudnn_benchmark=_cudnn_benchmark)
    model = load_model(weights, device=dev)

    # 99th-percentile normalisation, network-layout arrays
    stats = subject_norm_stats(f["b0_masked"], f["t1_masked"])
    inputs = build_network_inputs(f["b0_masked"], f["t1_masked"], f["dilated_mask"],
                                  f["brain_mask"], stats)
    res = run(model, inputs, dev)

    geom = geometry_from(f["b0_masked"])
    save_volume(res["vdm_mm"], geom, out / VDM)
    save_volume(res["b0_corrected"], geom, out / B0C)

    warnings = list(manifest.get("warnings", []))
    hz_path, hz_cmd = None, None
    if fieldmap:
        runner = ToolRunner(verbose)
        try:
            hz_cmd = make_fieldmap(out / VDM, out / HZ, runner)
            hz_path = out / HZ
        except ToolError as e:
            warnings.append(f"fieldmap_hz.nii.gz not written: {e}")

    record = {
        "vdmnet_version": __version__,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "outputs": {name: {"role": OUTPUT_ROLES[name], "sha256": vio.sha256_file(out / name)}
                    for name in (VDM, B0C, HZ) if (out / name).is_file()},
        "network_output": VDM,
        "derived_outputs": [n for n in (B0C, HZ) if (out / n).is_file()],
        "normalization": {"method": NORMALIZATION_NAME,
                          "b0_p99": float(stats["b0_max"]), "t1_p99": float(stats["t1_max"])},
        "checkpoint": model.vdmnet_checkpoint,
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor(),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                     "numpy": np.__version__, "nibabel": nib.__version__},
        "preprocessing": {"dir": str(pre),
                          "manifest_sha256": vio.sha256_file(pre / pp.MANIFEST),
                          "mask_dilation": manifest["mask_dilation"],
                          "reference_grid_sha256": manifest["reference_grid"]["sha256"],
                          "phase_encoding": manifest["phase_encoding"],
                          "tools": manifest.get("tools", {}),
                          "network_inputs_sha256": {k: vio.sha256_file(p) for k, p in f.items()}},
        "conventions": {"grid": "NIMH reference grid 128x128x80, 1.8125x1.8125x2.0 mm, LAS",
                        "vdm_axis": "second voxel axis (phase encoding, BIDS 'j')",
                        "readout_time_s": 0.040356, "pe_voxel_size_mm": 1.8125},
        "fieldmap_command": hz_cmd,
        "eddy_acqp": eddy_acqp_lines() if hz_path else None,
        "warnings": warnings,
    }
    vio.write_json(out / RUN_JSON, record)
    return InferenceResult(out, out / VDM, out / B0C, hz_path, record)


def predict(b0, t1, mask_dilation: int, out_dir, fs_license=None,
            device: str = "auto", weights=None, deterministic: bool = False,
            reference_grid=None, fastsurfer_dir=None, fieldmap: bool = False,
            verbose: bool = False) -> InferenceResult:
    """``preprocess`` into ``<out_dir>/preprocessing``, then ``infer`` into ``out_dir``."""
    out = Path(out_dir)
    preprocess(b0, t1, mask_dilation, out / PREPROC_SUBDIR, fs_license=fs_license,
               reference_grid=reference_grid,
               fastsurfer_dir=fastsurfer_dir, verbose=verbose)
    return infer(out / PREPROC_SUBDIR, out, device=device, weights=weights,
                 deterministic=deterministic, fieldmap=fieldmap, verbose=verbose)
