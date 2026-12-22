"""predict == preprocess + infer on synthetic data (fake FSL tools, original checkpoint on CPU)."""
import nibabel as nib
import numpy as np
import pytest

from conftest import blob, save
from test_preprocess_cache import FakeRunner
from vdmnet import pipeline, preprocessing as pp
from vdmnet import weights


@pytest.fixture
def ckpt():
    for _, cand in weights.candidate_paths(None):
        if cand.is_file() and weights.sha256_file(cand) == weights.CHECKPOINT_SHA256:
            return cand
    pytest.skip("original checkpoint not available")


def test_predict_equals_preprocess_then_infer(make_b0, reference_grid, tmp_path, monkeypatch, ckpt):
    fs = tmp_path / "fs" / "sub"
    (fs / "mri").mkdir(parents=True)
    (fs / "scripts").mkdir()
    t1 = blob((40, 40, 40), 3)
    nib.save(nib.MGHImage(t1, np.eye(4)), str(fs / "mri" / "orig_nu.mgz"))
    nib.save(nib.MGHImage((t1 > 0).astype(np.uint8), np.eye(4)), str(fs / "mri" / "mask.mgz"))
    (fs / "scripts" / "build.log").write_text("cmd\ndate\n2.2.0+9f37d02\n")
    monkeypatch.setattr(pipeline, "ToolRunner", lambda verbose=False: FakeRunner())
    b0 = make_b0(shape=(64, 64, 40))
    t1p = save(tmp_path / "t1.nii.gz", blob((40, 40, 40), 3))
    kw = dict(reference_grid=reference_grid, fastsurfer_dir=fs)
    pipeline.preprocess(b0, t1p, 3, tmp_path / "pre", **kw)
    r1 = pipeline.infer(tmp_path / "pre", tmp_path / "inf", device="cpu", weights=ckpt)
    r2 = pipeline.predict(b0, t1p, 3, tmp_path / "pred", device="cpu", weights=ckpt, **kw)
    for name in (pipeline.VDM, pipeline.B0C):
        a, b = nib.load(str(r1.out_dir / name)), nib.load(str(r2.out_dir / name))
        assert np.array_equal(np.asarray(a.dataobj), np.asarray(b.dataobj))
        assert a.header.binaryblock == b.header.binaryblock
    assert r1.fieldmap_hz is None and not (r1.out_dir / pipeline.HZ).exists()
    rec = r1.run_record
    assert rec["network_output"] == pipeline.VDM
    assert rec["cudnn_benchmark"] is False and rec["cudnn_deterministic"] is False
    assert (tmp_path / "pred" / pipeline.PREPROC_SUBDIR / pp.MANIFEST).is_file()
    assert not list(b0.parent.glob("*.json"))                  # no sidecar was used
    assert rec["preprocessing"]["phase_encoding"]["value"] is None
