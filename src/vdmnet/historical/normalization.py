"""Network inputs and intensity normalisation (99th percentile).

The statements follow NiftiDataset.__init__ (per-subject statistics, normalize=True,
use_percentile=99) and preprocess_to_hdf5 (tensor construction and _norm) of the original code,
in the same order and with the same data types, restricted to the four images used at inference
(b0, T1, dilated mask, brain mask). The two warning print calls are replaced by logging. The
final float32 cast matches the HDF5 storage from which the original inference read its inputs.
This normalisation was used for the external-cohort evaluation; it is not configurable.

numpy 1.26 is required: numpy 2 changes scalar type promotion.
"""
import logging

import nibabel as nib
import numpy as np

from .layout import _prep

log = logging.getLogger(__name__)

USE_PERCENTILE = 99          # NiftiDataset(..., use_percentile=99)
NORMALIZATION_NAME = "99th percentile within the dilated mask (original external-cohort inference)"


def subject_norm_stats(b0_file, t1_file, use_percentile=USE_PERCENTILE):
    """Per-subject statistics, exactly as ``NiftiDataset.__init__`` (``normalize=True``).

    ``b0_file`` / ``t1_file`` are the masked b0 and the masked, registered T1 (NIMH grid).
    """
    b0d = nib.load(b0_file).get_fdata()
    t1d = nib.load(t1_file).get_fdata()
    b0_pos = b0d[b0d > 0]
    t1_pos = t1d[t1d > 0]
    if b0_pos.size == 0:
        log.warning("B0 has no positive voxels, using global max")
        b0_pos = b0d.flatten()
    if t1_pos.size == 0:
        log.warning("T1 has no positive voxels, using global max")
        t1_pos = t1d.flatten()
    b0_max = np.percentile(b0_pos, use_percentile)
    t1_max = np.percentile(t1_pos, use_percentile)
    return {'b0_min': 0., 'b0_max': b0_max,
            't1_min': 0., 't1_max': t1_max}


def build_network_inputs(b0_file, t1_file, mask_file, nond_mask_file, norm):
    """Network-layout arrays, exactly as ``preprocess_to_hdf5`` builds them.

    Returns float32 arrays [D, H, W] named as the datasets of the original HDF5 files:
    ``b0_volume``, ``t1_volume``, ``d_t1mask``, ``nond_t1mask``, ``norm_b0``, ``norm_t1``.
    """
    b0_raw    = nib.load(b0_file).get_fdata().astype(np.float32)
    t1_raw    = nib.load(t1_file).get_fdata().astype(np.float32)
    mask_raw  = nib.load(mask_file).get_fdata().astype(np.float32)
    nond_raw  = nib.load(nond_mask_file).get_fdata().astype(np.float32)

    mask_raw = (mask_raw > 0.5).astype(np.float32)
    nond_raw = (nond_raw > 0.5).astype(np.float32)

    b0_raw   *= mask_raw; t1_raw *= mask_raw

    b0    = _prep(b0_raw);   t1    = _prep(t1_raw)
    mask  = _prep(mask_raw)
    nond  = _prep(nond_raw)

    b0mn, b0mx = norm['b0_min'], norm['b0_max']
    t1mn, t1mx = norm['t1_min'], norm['t1_max']

    def _norm(arr, mn, mx):
        n = 2.*(np.clip(arr,mn,mx)-mn)/(mx-mn+1e-8)-1.
        return n*mask + (-1.)*(1.-mask)

    b0_n   = _norm(b0,   b0mn, b0mx)
    t1_n   = _norm(t1,   t1mn, t1mx)

    # The original HDF5 datasets are float32; storing and reading back is a float32 cast.
    arrays = {'b0_volume': b0, 't1_volume': t1, 'd_t1mask': mask, 'nond_t1mask': nond,
              'norm_b0': b0_n, 'norm_t1': t1_n}
    return {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
