"""Synthetic test data only (no participant data)."""
import json

import nibabel as nib
import numpy as np
import pytest

LAS = np.diag([-1.8125, 1.8125, 2.0, 1.0])


def save(path, data, affine=LAS, dtype=None):
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype or np.asarray(data).dtype), affine)
    img.set_qform(affine, 1)
    img.set_sform(affine, 1)
    nib.save(img, str(path))
    return path


def blob(shape, seed=0):
    """Smooth positive 'head' with background zeros."""
    rng = np.random.RandomState(seed)
    g = np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij")
    r = np.sqrt(sum(x ** 2 for x in g))
    return ((r < 0.7) * (100 + 50 * rng.rand(*shape))).astype(np.float32)


@pytest.fixture
def make_b0(tmp_path):
    def _make(name="b0.nii.gz", shape=(32, 32, 20), affine=LAS, ped=None, ndim=3):
        data = blob(shape)
        if ndim == 4:
            data = np.stack([data, data], -1)
        p = save(tmp_path / name, data, affine)
        if ped is not None:                       # optional BIDS sidecar; none by default
            (tmp_path / name.replace(".nii.gz", ".json")).write_text(
                json.dumps({"PhaseEncodingDirection": ped}))
        return p
    return _make


@pytest.fixture
def reference_grid(tmp_path):
    return save(tmp_path / "ref_grid.nii.gz", np.zeros((128, 128, 80), np.float32))
