"""Input validation, checkpoint verification, field-map constant and CLI argument handling."""
import shutil

import nibabel as nib
import numpy as np
import pytest
import torch
from click.testing import CliRunner

from vdmnet import io as vio
from vdmnet import weights as W
from vdmnet.cli import main
from vdmnet.fieldmap import SCALE_STRING, fieldmap_command

RAS = np.diag([1.8125, 1.8125, 2.0, 1.0])
LPS = np.diag([-1.8125, -1.8125, 2.0, 1.0])


# ---- b0 validation --------------------------------------------------------------------------
def test_b0_sidecar_j_accepted(make_b0):
    r = vio.check_b0(make_b0(ped="j"))
    assert r["phase_encoding"]["value"] == "j" and r["axcodes"] == "LAS"


def test_b0_sidecar_jminus_rejected(make_b0):
    with pytest.raises(vio.InputError, match="'j-'"):
        vio.check_b0(make_b0(ped="j-"))


def test_b0_sidecar_other_axis_rejected(make_b0):
    with pytest.raises(vio.InputError, match="'i'"):
        vio.check_b0(make_b0(ped="i"))


def test_b0_without_sidecar_accepted(make_b0):
    p = make_b0()
    assert not p.with_name("b0.json").exists()
    r = vio.check_b0(p)
    assert r["phase_encoding"]["value"] is None and r["axcodes"] == "LAS"


def test_b0_sidecar_without_ped_accepted(make_b0, tmp_path):
    p = make_b0()
    (tmp_path / "b0.json").write_text('{"RepetitionTime": 7.8}')
    assert vio.check_b0(p)["phase_encoding"]["value"] is None


def test_b0_ras_accepted_lps_rejected(make_b0):
    assert vio.check_b0(make_b0("ras.nii.gz", affine=RAS))["axcodes"] == "RAS"
    with pytest.raises(vio.InputError, match="orientation"):
        vio.check_b0(make_b0("lps.nii.gz", affine=LPS))


def test_b0_4d_rejected(make_b0):
    with pytest.raises(vio.InputError, match="fslroi"):
        vio.check_b0(make_b0(ndim=4))


def test_on_grid_detection(make_b0):
    assert vio.check_b0(make_b0("g.nii.gz", shape=(128, 128, 80)))["on_nimh_grid"]
    assert not vio.check_b0(make_b0("r.nii.gz", shape=(128, 128, 80), affine=RAS))["on_nimh_grid"]
    assert not vio.check_b0(make_b0("s.nii.gz", shape=(96, 96, 60)))["on_nimh_grid"]


# ---- checkpoint -----------------------------------------------------------------------------
def test_wrong_checkpoint_rejected(tmp_path):
    from vdmnet.historical.model import UNetSimple
    p = tmp_path / "other.pth"
    torch.save(UNetSimple(2, 1).state_dict(), p)
    with pytest.raises(W.WeightsError, match="SHA-256"):
        W.find_weights(p)
    with pytest.raises(W.WeightsError):
        W.install_checkpoint(from_file=p, dest=tmp_path / "cache")
    assert not (tmp_path / "cache" / "best_model.pth").exists()


def test_default_download_url():
    assert W.DEFAULT_DOWNLOAD_URL == (
        "https://zenodo.org/api/records/25541573/files/checkpoints.zip/content")


def test_no_download_location(monkeypatch):
    monkeypatch.setattr(W, "DEFAULT_DOWNLOAD_URL", None)
    with pytest.raises(W.WeightsError, match="No download location"):
        W.install_checkpoint()


def test_original_checkpoint_strict_load():
    repo = W._repo_checkpoint()
    if not repo.is_file():
        pytest.skip("source checkout with model_weights/ not available")
    model = W.load_model(repo, device="cpu")
    assert model.vdmnet_checkpoint["sha256"] == W.CHECKPOINT_SHA256
    assert not model.training


def _zip(path, entries):
    import zipfile
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return path


def test_archive_install_and_offline_load(tmp_path, monkeypatch):
    repo = W._repo_checkpoint()
    if not repo.is_file():
        pytest.skip("source checkout with model_weights/ not available")
    archive = _zip(tmp_path / "checkpoints.zip", [("best_model.pth", repo.read_bytes())])
    monkeypatch.setattr(W, "ARCHIVE_SHA256", W.sha256_file(archive))
    cache = tmp_path / "cache"
    p = W.install_checkpoint(from_file=archive, dest=cache)
    assert W.sha256_file(p) == W.CHECKPOINT_SHA256
    assert sorted(x.name for x in cache.iterdir()) == ["best_model.pth"]

    def no_network(*a, **k):
        raise AssertionError("network access during model loading")
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    model = W.load_model(p, device="cpu")
    assert model.vdmnet_checkpoint["sha256"] == W.CHECKPOINT_SHA256


def test_archive_wrong_checksum_rejected(tmp_path):
    archive = _zip(tmp_path / "checkpoints.zip", [("best_model.pth", b"not a checkpoint")])
    with pytest.raises(W.WeightsError, match="neither"):
        W.install_checkpoint(from_file=archive, dest=tmp_path / "cache")
    assert list((tmp_path / "cache").iterdir()) == []


@pytest.mark.parametrize("entries, match", [
    ([("../best_model.pth", b"x")], "only best_model.pth"),
    ([("/best_model.pth", b"x")], "only best_model.pth"),
    ([("models/best_model.pth", b"x")], "only best_model.pth"),
    ([("best_model.pth", b"x"), ("notes.txt", b"x")], "only best_model.pth"),
    ([("best_model.pth", b"x")], "bytes, expected"),
])
def test_archive_unexpected_contents_rejected(tmp_path, monkeypatch, entries, match):
    work = tmp_path / "work"
    work.mkdir()
    archive = _zip(work / "checkpoints.zip", entries)
    monkeypatch.setattr(W, "ARCHIVE_SHA256", W.sha256_file(archive))
    cache = tmp_path / "cache"
    with pytest.raises(W.WeightsError, match=match):
        W.install_checkpoint(from_file=archive, dest=cache)
    assert list(cache.iterdir()) == []
    assert sorted(x.name for x in tmp_path.iterdir()) == ["cache", "work"]


# ---- field map --------------------------------------------------------------------------------
def test_fieldmap_scale_and_command():
    assert SCALE_STRING == "0.0731452500"
    assert fieldmap_command("v.nii.gz", "h.nii.gz") == ["fslmaths", "v.nii.gz", "-div", "0.0731452500", "h.nii.gz"]


@pytest.mark.skipif(shutil.which("fslmaths") is None, reason="FSL not installed")
def test_fieldmap_values(tmp_path):
    import nibabel as nib
    from conftest import save
    from vdmnet.fieldmap import make_fieldmap
    from vdmnet.tools import ToolRunner
    v = np.linspace(-3, 3, 4 * 4 * 2, dtype=np.float32).reshape(4, 4, 2)
    save(tmp_path / "v.nii.gz", v)
    make_fieldmap(tmp_path / "v.nii.gz", tmp_path / "h.nii.gz", ToolRunner())
    h = nib.load(str(tmp_path / "h.nii.gz")).get_fdata(dtype=np.float32)
    np.testing.assert_allclose(h, v / np.float32(0.07314525), rtol=1e-6)


# ---- CLI -------------------------------------------------------------------------------------
def test_cli_help_and_version():
    r = CliRunner().invoke(main, ["--help"])
    assert r.exit_code == 0
    for cmd in ("predict", "preprocess", "infer", "check-env", "download-model"):
        assert cmd in r.output
    r = CliRunner().invoke(main, ["--version"])
    assert r.exit_code == 0 and "vdmnet" in r.output


def test_cli_requires_mask_dilation(make_b0, tmp_path):
    b0 = make_b0()
    r = CliRunner().invoke(main, ["predict", "--b0", str(b0), "--t1", str(b0), "--out", str(tmp_path / "o")])
    assert r.exit_code == 2 and "--mask-dilation" in r.output
    r = CliRunner().invoke(main, ["preprocess", "--b0", str(b0), "--t1", str(b0), "--out",
                                  str(tmp_path / "o"), "--mask-dilation", "0"])
    assert r.exit_code == 2


def test_cli_no_normalization_option():
    for cmd in ("predict", "preprocess", "infer"):
        out = CliRunner().invoke(main, [cmd, "--help"]).output
        assert "normaliz" not in out.lower() and "readout" not in out.lower()


def test_cli_infer_rejects_non_preprocessing_dir(tmp_path):
    r = CliRunner().invoke(main, ["infer", "--preproc", str(tmp_path), "--out", str(tmp_path / "o")])
    assert r.exit_code == 1 and "vdmnet_preproc.json" in r.output


def test_cli_no_pe_confirmation_option(make_b0, tmp_path):
    for cmd in ("predict", "preprocess"):
        assert "confirm-pe" not in CliRunner().invoke(main, [cmd, "--help"]).output
    b0 = make_b0()
    r = CliRunner().invoke(main, ["preprocess", "--b0", str(b0), "--t1", str(b0), "--out",
                                  str(tmp_path / "o"), "--mask-dilation", "18", "--confirm-pe-j"])
    assert r.exit_code == 2 and "No such option" in r.output


def test_cli_option_sets():
    helps = {c: CliRunner().invoke(main, [c, "--help"]).output for c in ("predict", "preprocess", "infer")}
    for c in ("predict", "infer"):
        assert "--fieldmap" in helps[c] and "--deterministic" in helps[c]
    assert "--fieldmap" not in helps["preprocess"]
    assert all("benchmark" not in h.lower() for h in helps.values())


def test_configure_torch_settings():
    import torch
    from vdmnet.inference import configure_torch
    saved = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
             torch.are_deterministic_algorithms_enabled())
    try:
        configure_torch("cpu")
        assert (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                torch.are_deterministic_algorithms_enabled()) == (False, False, False)
        configure_torch("cpu", deterministic=True)
        assert (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                torch.are_deterministic_algorithms_enabled()) == (False, True, True)
        configure_torch("cpu", cudnn_benchmark=True)
        assert torch.backends.cudnn.benchmark and not torch.backends.cudnn.deterministic
        with pytest.raises(ValueError):
            configure_torch("cpu", deterministic=True, cudnn_benchmark=True)
    finally:
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved[:2]
        torch.use_deterministic_algorithms(saved[2])


def test_bundled_reference_grid():
    from vdmnet import io as vio
    from vdmnet import preprocessing as pp
    p = pp.resolve_reference_grid()
    assert p == pp.bundled_reference_grid()
    assert vio.sha256_file(p) == pp.REFERENCE_GRID_SHA256
    img = nib.load(str(p))
    assert img.shape == (128, 128, 80)
    assert img.header.get_zooms()[:3] == (1.8125, 1.8125, 2.0)
    assert nib.aff2axcodes(img.affine) == ("L", "A", "S")
    assert int(img.header["qform_code"]) == 1 and int(img.header["sform_code"]) == 1
    assert not np.asarray(img.dataobj).any()
    assert len(img.header.extensions) == 0 and bytes(img.header["descrip"]).strip(b"\0") == b""


# ---- temporary files after failed or interrupted downloads -----------------------------------
class _Response:
    """Stands in for urlopen(): yields some bytes, then fails with ``error``."""

    def __init__(self, error):
        self.chunks, self.error = [b"partial checkpoint data"], error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        if self.chunks:
            return self.chunks.pop()
        raise self.error


def _existing_checkpoint(cache):
    """The original checkpoint when available, otherwise a stand-in file; returns its bytes."""
    repo = W._repo_checkpoint()
    data = repo.read_bytes() if repo.is_file() else b"existing checkpoint"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "best_model.pth").write_bytes(data)
    return data


def test_failed_download_leaves_no_temporary_file(tmp_path, monkeypatch):
    import urllib.error

    def unreachable(*a, **k):
        raise urllib.error.URLError("unreachable")
    monkeypatch.setattr(W.urllib.request, "urlopen", unreachable)
    cache = tmp_path / "cache"
    with pytest.raises(urllib.error.URLError):
        W.install_checkpoint(url="https://example.invalid/checkpoints.zip", dest=cache)
    assert list(cache.iterdir()) == []


@pytest.mark.parametrize("error", [ConnectionResetError("reset"), KeyboardInterrupt()])
def test_interrupted_download_leaves_no_temporary_file(tmp_path, monkeypatch, error):
    monkeypatch.setattr(W.urllib.request, "urlopen", lambda *a, **k: _Response(error))
    cache = tmp_path / "cache"
    with pytest.raises(type(error)):
        W.install_checkpoint(url="https://example.invalid/checkpoints.zip", dest=cache)
    assert list(cache.iterdir()) == []


def test_failed_download_keeps_existing_checkpoint_and_other_files(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    data = _existing_checkpoint(cache)
    other = cache / "tmpother.part"          # temporary file of another, concurrent download
    other.write_bytes(b"in progress")
    monkeypatch.setattr(W.urllib.request, "urlopen",
                        lambda *a, **k: _Response(ConnectionResetError("reset")))
    with pytest.raises(ConnectionResetError):
        W.install_checkpoint(url="https://example.invalid/checkpoints.zip", dest=cache)
    assert sorted(x.name for x in cache.iterdir()) == ["best_model.pth", "tmpother.part"]
    assert (cache / "best_model.pth").read_bytes() == data
    assert other.read_bytes() == b"in progress"


def test_rejected_download_keeps_existing_checkpoint(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    data = _existing_checkpoint(cache)

    class Wrong(_Response):
        def read(self, n=-1):
            return self.chunks.pop() if self.chunks else b""
    monkeypatch.setattr(W.urllib.request, "urlopen", lambda *a, **k: Wrong(None))
    with pytest.raises(W.WeightsError, match="nothing was stored"):
        W.install_checkpoint(url="https://example.invalid/checkpoints.zip", dest=cache)
    assert sorted(x.name for x in cache.iterdir()) == ["best_model.pth"]
    assert (cache / "best_model.pth").read_bytes() == data
