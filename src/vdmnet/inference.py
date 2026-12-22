"""Model inference and b0 correction.

Same statements as the forward pass of the original test-time inference:

    vdm  = model(cat[b0_norm, t1_norm]) * dilated_mask      # network output (mm)
    warp = apply_vdm_to_volume(b0, vdm, 1.8125)             # b0 masked by the dilated mask
    jac  = compute_Jacobian_field(vdm, 1.8125)
    b0c  = jac * warp * (brain_mask > 0.5)                  # corrected b0

The reference images that the original code loaded for evaluation are not needed. Batch size 1,
float32, no gradients.
"""
from __future__ import annotations

import numpy as np

from .historical.constants import VOXEL_SIZE_Y
from .historical.layout import _apply_geometry, _to_nifti_vol


def configure_torch(device: str = "auto", deterministic: bool = False, cudnn_benchmark: bool = False):
    """Select the device and the cuDNN settings.

    Default: ``cudnn.benchmark = False``, the setting of the original external-cohort
    inference. ``deterministic=True`` also restricts PyTorch and cuDNN to deterministic
    algorithms, so repeated GPU runs give identical results; these algorithms can differ from
    the default ones in the last digits (about 1e-3 mm in the VDM).
    ``cudnn_benchmark=True`` reproduces the setting of the original in-domain test run and is
    kept for regression comparisons only.
    """
    import os

    import torch
    if deterministic and cudnn_benchmark:
        raise ValueError("deterministic and cudnn_benchmark are mutually exclusive")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
    return torch.device(device)


def run(model, inputs: dict, device, return_intermediates: bool = False) -> dict:
    """Predict the VDM and correct the b0 (arrays in network layout).

    ``inputs`` comes from ``build_network_inputs``. Returns float32 arrays ``vdm_mm`` and
    ``b0_corrected``, plus ``warped_b0`` and ``jacobian`` if ``return_intermediates``.
    """
    import torch

    from .historical.warp import apply_vdm_to_volume, compute_Jacobian_field

    shapes = {k: inputs[k].shape for k in ("b0_volume", "d_t1mask", "nond_t1mask", "norm_b0", "norm_t1")}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"Network inputs must share one grid, got {shapes}")

    def T(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)[None, None]).to(device)

    model.eval()
    with torch.no_grad():
        b0 = T(inputs["b0_volume"])
        mask = T(inputs["d_t1mask"])
        nond_mask = T(inputs["nond_t1mask"])
        b0_norm = T(inputs["norm_b0"])
        t1_norm = T(inputs["norm_t1"])

        pred_vdm = model(torch.cat([b0_norm, t1_norm], 1)) * mask

        corr_b0 = apply_vdm_to_volume(b0, pred_vdm, VOXEL_SIZE_Y, device)
        jac = compute_Jacobian_field(pred_vdm, VOXEL_SIZE_Y)
        final_corr = jac * corr_b0 * (nond_mask > 0.5).float()

    out = {"vdm_mm": pred_vdm[0].cpu().squeeze().numpy(),
           "b0_corrected": final_corr[0].cpu().squeeze().numpy()}
    if return_intermediates:
        out["warped_b0"] = corr_b0[0].cpu().squeeze().numpy()
        out["jacobian"] = jac[0].cpu().squeeze().numpy()
    return out


def geometry_from(nifti_path) -> dict:
    """Header geometry for the outputs (that of the masked b0 on the NIMH grid)."""
    import nibabel as nib
    vi = nib.load(nifti_path)
    return {"affine": vi.affine, "qform": vi.get_qform(coded=True), "sform": vi.get_sform(coded=True)}


def save_volume(vol, geom: dict, path) -> None:
    """Write an array in network layout as NIfTI with the geometry ``geom``."""
    import nibabel as nib
    ni = nib.Nifti1Image(_to_nifti_vol(vol), geom["affine"])
    _apply_geometry(ni, geom)
    nib.save(ni, str(path))
