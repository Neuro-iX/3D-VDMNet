"""Layout, model, warp, normalisation and inference wrapper on synthetic data (CPU)."""
import numpy as np
import pytest
import torch

from conftest import blob, save
from vdmnet.historical.layout import _prep, _to_nifti_vol
from vdmnet.historical.model import UNetSimple
from vdmnet.historical.normalization import build_network_inputs, subject_norm_stats
from vdmnet.historical.warp import apply_vdm_to_volume, compute_Jacobian_field
from vdmnet.inference import geometry_from, run, save_volume


def test_layout_round_trip():
    v = np.random.RandomState(1).rand(128, 128, 80).astype(np.float32)
    p = _prep(v)
    assert p.shape == (80, 128, 128)           # [D=Z, H=reversed Y (PE axis), W=X]
    assert np.array_equal(p[:, :, 5], v[5, ::-1, :].T)
    assert np.array_equal(_to_nifti_vol(p), v)


def test_model_size_and_shape():
    m = UNetSimple(in_channels=2, out_channels=1).eval()
    assert sum(p.numel() for p in m.parameters()) == 1_436_577
    with torch.no_grad():
        y = m(torch.zeros(1, 2, 16, 16, 16))
    assert y.shape == (1, 1, 16, 16, 16)


def test_zero_vdm_is_identity():
    torch.manual_seed(0)
    b0 = torch.rand(1, 1, 8, 16, 12)
    vdm = torch.zeros(1, 1, 8, 16, 12)
    # float32 rounding of the normalised sampling grid gives errors of about 1.5e-6
    assert torch.allclose(apply_vdm_to_volume(b0, vdm, 1.8125, "cpu"), b0, atol=1e-5)
    assert torch.equal(compute_Jacobian_field(vdm, 1.8125), torch.ones_like(vdm))


def test_jacobian_clamp():
    vdm = torch.zeros(1, 1, 2, 4, 2)
    vdm[:, :, :, 2:, :] = 10.0                   # large positive step along H
    assert compute_Jacobian_field(vdm, 1.8125).min().item() == pytest.approx(0.1)


def _subject(tmp_path, shape=(32, 32, 16)):
    b0 = blob(shape, 0)
    t1 = blob(shape, 1) * 3
    dil = (b0 > 0).astype(np.float32)
    nd = np.zeros(shape, np.float32)
    nd[8:24, 8:24, 4:12] = 1
    f = {k: save(tmp_path / f"{k}.nii.gz", v) for k, v in
         dict(b0=b0 * dil, t1=t1 * dil, dil=dil, nd=nd).items()}
    return f, b0, t1, dil


def test_p99_normalisation(tmp_path):
    f, b0, t1, dil = _subject(tmp_path)
    st = subject_norm_stats(f["b0"], f["t1"])
    assert st["b0_min"] == 0.0 and st["t1_min"] == 0.0
    assert st["b0_max"] == np.percentile((b0 * dil)[(b0 * dil) > 0].astype(np.float64), 99)
    x = build_network_inputs(f["b0"], f["t1"], f["dil"], f["nd"], st)
    assert set(x) == {"b0_volume", "t1_volume", "d_t1mask", "nond_t1mask", "norm_b0", "norm_t1"}
    for v in x.values():
        assert v.dtype == np.float32 and v.shape == (16, 32, 32)
    m = x["d_t1mask"] > 0.5
    assert np.all(x["norm_b0"][~m] == -1.0)
    assert x["norm_b0"].min() >= -1.0 and x["norm_b0"].max() <= 1.0
    assert x["norm_b0"][m].max() == pytest.approx(1.0, abs=1e-6)


def test_run_and_save(tmp_path):
    f, *_ = _subject(tmp_path, (16, 16, 16))
    x = build_network_inputs(f["b0"], f["t1"], f["dil"], f["nd"], subject_norm_stats(f["b0"], f["t1"]))
    torch.manual_seed(0)
    model = UNetSimple(2, 1).eval()
    r = run(model, x, torch.device("cpu"), return_intermediates=True)
    assert set(r) == {"vdm_mm", "b0_corrected", "warped_b0", "jacobian"}
    assert np.all(r["vdm_mm"][x["d_t1mask"] == 0] == 0)            # VDM masked by dilated mask
    assert np.all(r["b0_corrected"][x["nond_t1mask"] == 0] == 0)   # corrected b0 masked by brain mask
    geom = geometry_from(f["b0"])
    save_volume(r["vdm_mm"], geom, tmp_path / "vdm.nii.gz")
    import nibabel as nib
    a, b = nib.load(str(tmp_path / "vdm.nii.gz")), nib.load(str(f["b0"]))
    assert np.array_equal(a.affine, b.affine) and a.shape == b.shape
    assert a.get_data_dtype() == np.float32
