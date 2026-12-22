"""Array layout between NIfTI and network tensors, and output header geometry.

Copied without modification from training/train_and_evaluate.py, the script that trained
the released model; _prep is the reorientation step of preprocess_to_hdf5,
moved to module level. Do not edit: tests/test_historical_provenance.py checks every
definition against its recorded AST hash.
"""
import nibabel as nib
import numpy as np


def _prep(vol):
    v = np.rot90(vol, k=-3, axes=(0,1))
    return np.ascontiguousarray(np.transpose(v, (2,0,1)))


def _to_nifti_vol(arr):
    """Squeeze → transpose → rot90 to match NIfTI orientation."""
    v = np.squeeze(arr)
    v = np.transpose(v, (1, 2, 0))
    return np.rot90(v, k=3, axes=(0, 1)).copy()


def _apply_geometry(img: nib.Nifti1Image, geom: dict, default_code: int = 1) -> None:
    qform_mat, qform_code = geom["qform"]
    sform_mat, sform_code = geom["sform"]

    img.set_qform(qform_mat if qform_mat is not None else geom["affine"],
                  int(qform_code) if qform_code else default_code)
    img.set_sform(sform_mat if sform_mat is not None else geom["affine"],
                  int(sform_code) if sform_code else default_code)
