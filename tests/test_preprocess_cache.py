"""Stage cache, re-dilation and stale-output protection, with a fake tool runner (no FSL needed)."""
import json
import shutil

import nibabel as nib
import numpy as np
import pytest

from conftest import blob, save
from vdmnet import preprocessing as pp
from vdmnet.tools import ToolRunner


class FakeRunner(ToolRunner):
    """Emulates the external commands with simple numpy operations; records every call."""

    def tool(self, name):
        return name

    def run(self, cmd, cwd=None):
        cmd = [str(c) for c in cmd]
        self.history.append(" ".join(cmd))
        exe = cmd[0]
        if exe == "flirt":
            a, i = {}, 1
            while i < len(cmd):
                if cmd[i] == "-applyxfm":
                    i += 1
                    continue
                a[cmd[i]] = cmd[i + 1]
                i += 2
            ref = nib.load(a["-ref"])
            src = nib.load(a["-in"]).get_fdata()
            out = np.zeros(ref.shape, np.float32)
            s = tuple(slice(0, min(x, y)) for x, y in zip(ref.shape, src.shape))
            out[s] = src[s]
            save(a["-out"], out, ref.affine)
            if "-omat" in a:
                np.savetxt(a["-omat"], np.eye(4))
        elif exe == "fslmaths":
            img = nib.load(cmd[1])
            x = img.get_fdata()
            if "-mas" in cmd:
                x = x * (nib.load(cmd[cmd.index("-mas") + 1]).get_fdata() > 0)
            for _ in range(cmd.count("-dilM")):
                x = np.maximum(x, np.roll(x, 1, 0))
            if "-bin" in cmd:
                x = (x > 0).astype(np.float32)
            save(cmd[-1], x.astype(np.float32), img.affine)
        elif exe == "mri_convert":
            img = nib.load(cmd[1])
            save(cmd[2], np.asarray(img.dataobj), img.affine)
        else:
            raise AssertionError(cmd)


@pytest.fixture
def fs_dir(tmp_path):
    d = tmp_path / "fs" / "sub"
    (d / "mri").mkdir(parents=True)
    (d / "scripts").mkdir()
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    t1 = blob((40, 40, 40), 3)
    nib.save(nib.MGHImage(t1, aff), str(d / "mri" / "orig_nu.mgz"))
    nib.save(nib.MGHImage((t1 > 0).astype(np.uint8), aff), str(d / "mri" / "mask.mgz"))
    (d / "scripts" / "build.log").write_text("cmd\ndate\n2.2.0+9f37d02\n")
    return d


def _pre(make_b0, reference_grid, fs_dir, out, n, runner=None, **kw):
    b0 = make_b0(shape=(64, 64, 40))
    t1 = save(out.parent / "t1.nii.gz", blob((40, 40, 40), 3))
    return pp.run_preprocessing(b0, t1, n, out, reference_grid=reference_grid,
                                fastsurfer_dir=fs_dir, runner=runner or FakeRunner(), **kw)


def test_full_then_redilation(make_b0, reference_grid, fs_dir, tmp_path):
    out = tmp_path / "pre"
    r1 = _pre(make_b0, reference_grid, fs_dir, out, 18)
    assert r1.reused_stages == [] and r1.manifest["complete"]
    assert r1.manifest["phase_encoding"]["value"] is None       # no sidecar, no confirmation
    assert r1.manifest["tools"]["fastsurfer"] == "2.2.0+9f37d02"
    for p in r1.files.values():
        assert p.is_file()
    assert (out / pp.QC_CMD).is_file()
    # identical rerun: everything reused, nothing recomputed
    r2 = _pre(make_b0, reference_grid, fs_dir, out, 18)
    assert r2.computed_stages == []
    # new dilation: only the dilation-dependent stages are recomputed
    runner = FakeRunner()
    r3 = _pre(make_b0, reference_grid, fs_dir, out, 10, runner=runner)
    assert r3.computed_stages == ["04_dilated_mask", "05_masked_inputs"]
    assert sum("-dilM" in c for c in runner.history) == 1
    assert runner.history[0].count("-dilM") == 10
    assert r3.manifest["mask_dilation"] == 10
    pp.verify_for_inference(out)


def test_modified_output_is_detected(make_b0, reference_grid, fs_dir, tmp_path):
    out = tmp_path / "pre"
    _pre(make_b0, reference_grid, fs_dir, out, 18)
    save(out / pp.B0_MASKED, np.ones((128, 128, 80), np.float32))
    with pytest.raises(pp.PreprocessError, match="modified"):
        pp.verify_for_inference(out)
    # rerunning preprocessing repairs it (stage 05 recomputed, earlier stages reused)
    r = _pre(make_b0, reference_grid, fs_dir, out, 18)
    assert r.computed_stages == ["05_masked_inputs"]
    pp.verify_for_inference(out)


def test_incomplete_and_missing(make_b0, reference_grid, fs_dir, tmp_path):
    out = tmp_path / "pre"
    _pre(make_b0, reference_grid, fs_dir, out, 18)
    (out / pp.T1_MASKED).unlink()
    with pytest.raises(pp.PreprocessError, match="Missing"):
        pp.verify_for_inference(out)
    m = pp.load_manifest(out)
    m["complete"] = False
    pp.vio.write_json(out / pp.MANIFEST, m)
    with pytest.raises(pp.PreprocessError, match="incomplete"):
        pp.verify_for_inference(out)


def test_on_grid_b0_copied_unchanged(make_b0, reference_grid, fs_dir, tmp_path):
    b0 = make_b0("grid_b0.nii.gz", shape=(128, 128, 80))
    t1 = save(tmp_path / "t1.nii.gz", blob((40, 40, 40), 3))
    runner = FakeRunner()
    pp.run_preprocessing(b0, t1, 5, tmp_path / "pre", reference_grid=reference_grid,
                         fastsurfer_dir=fs_dir, runner=runner)
    assert (tmp_path / "pre" / pp.B0_GRID).read_bytes() == b0.read_bytes()
    assert not any("-applyxfm" in c and "-init" not in c for c in runner.history)


def test_new_input_recomputes_everything(make_b0, reference_grid, fs_dir, tmp_path):
    out = tmp_path / "pre"
    _pre(make_b0, reference_grid, fs_dir, out, 18)
    fs2 = tmp_path / "fs2"
    shutil.copytree(fs_dir, fs2)
    t1 = blob((40, 40, 40), 7)
    nib.save(nib.MGHImage(t1, np.eye(4)), str(fs2 / "mri" / "orig_nu.mgz"))
    r = _pre(make_b0, reference_grid, fs2, out, 18)
    assert "02_fastsurfer" in r.computed_stages and "03_registration" in r.computed_stages
    assert "01_b0_nimh_grid" in r.reused_stages


def test_mask_dilation_must_be_positive(make_b0, reference_grid, fs_dir, tmp_path):
    with pytest.raises(pp.PreprocessError):
        _pre(make_b0, reference_grid, fs_dir, tmp_path / "pre", 0)


STAGES = ["01_b0_nimh_grid", "02_fastsurfer", "02_mgz_to_nifti", "03_registration",
          "04_brain_mask", "04_dilated_mask", "05_masked_inputs"]


def test_changed_reference_grid_invalidates_stage_01(make_b0, reference_grid, fs_dir, tmp_path):
    out = tmp_path / "pre"
    _pre(make_b0, reference_grid, fs_dir, out, 18)
    ref2 = tmp_path / "ref_grid2.nii.gz"
    img = nib.load(reference_grid)
    hdr = img.header.copy()
    hdr["descrip"] = b"other file, same geometry"
    nib.save(nib.Nifti1Image(np.zeros(img.shape, np.float32), img.affine, hdr), str(ref2))
    r = _pre(make_b0, ref2, fs_dir, out, 18)
    assert "01_b0_nimh_grid" in r.computed_stages
    assert r.manifest["reference_grid"]["sha256"] == pp.vio.sha256_file(ref2)


def test_changed_b0_recomputes_b0_dependent_stages(make_b0, reference_grid, fs_dir, tmp_path):
    out = tmp_path / "pre"
    _pre(make_b0, reference_grid, fs_dir, out, 18)
    b0 = save(tmp_path / "other_b0.nii.gz", blob((64, 64, 40), 5))
    t1 = out.parent / "t1.nii.gz"
    r = pp.run_preprocessing(b0, t1, 18, out, reference_grid=reference_grid,
                             fastsurfer_dir=fs_dir, runner=FakeRunner())
    assert r.computed_stages == ["01_b0_nimh_grid", "03_registration", "04_brain_mask",
                                 "04_dilated_mask", "05_masked_inputs"]


def test_sidecar_does_not_change_any_stage(make_b0, reference_grid, fs_dir, tmp_path):
    out = tmp_path / "pre"
    r1 = _pre(make_b0, reference_grid, fs_dir, out, 18)
    (tmp_path / "b0.json").write_text('{"PhaseEncodingDirection": "j"}')
    r2 = _pre(make_b0, reference_grid, fs_dir, out, 18)
    assert r2.computed_stages == [] and r2.manifest["phase_encoding"]["value"] == "j"
    assert {k: v["key"] for k, v in r1.manifest["stages"].items()} == \
           {k: v["key"] for k, v in r2.manifest["stages"].items()}


@pytest.mark.parametrize("tool", ["fsl", "mri_convert"])
def test_changed_tool_version_invalidates(make_b0, reference_grid, fs_dir, tmp_path, monkeypatch, tool):
    out = tmp_path / "pre"
    _pre(make_b0, reference_grid, fs_dir, out, 18)
    if tool == "fsl":
        monkeypatch.setattr(pp, "fsl_version", lambda: "0.0.0-test")
        expected = ["01_b0_nimh_grid", "03_registration", "04_brain_mask", "04_dilated_mask",
                    "05_masked_inputs"]
    else:
        monkeypatch.setattr(pp, "mri_convert_version", lambda: "freesurfer 0.0-test")
        expected = ["02_mgz_to_nifti"]
    r = _pre(make_b0, reference_grid, fs_dir, out, 18)
    assert r.computed_stages == expected


@pytest.mark.parametrize("rel,stage", [(pp.MAT, "03_registration"),
                                       (pp.DILMASK_T1, "04_dilated_mask"),
                                       (pp.MASK_T1, "02_mgz_to_nifti")])
def test_corrupted_or_missing_intermediate_is_recomputed(make_b0, reference_grid, fs_dir, tmp_path,
                                                         rel, stage):
    out = tmp_path / "pre"
    _pre(make_b0, reference_grid, fs_dir, out, 18)
    for damage in ("corrupt", "delete"):
        if damage == "corrupt":
            (out / rel).write_bytes(b"corrupted")
        else:
            (out / rel).unlink()
        r = _pre(make_b0, reference_grid, fs_dir, out, 18)
        assert stage in r.computed_stages
        assert "01_b0_nimh_grid" in r.reused_stages
        pp.verify_for_inference(out)


@pytest.mark.parametrize("content", ['{"format": 999}', "not json"])
def test_incompatible_manifest_is_not_reused(make_b0, reference_grid, fs_dir, tmp_path, content):
    out = tmp_path / "pre"
    _pre(make_b0, reference_grid, fs_dir, out, 18)
    (out / pp.MANIFEST).write_text(content)
    with pytest.raises(pp.PreprocessError):
        pp.verify_for_inference(out) if content.startswith("{") else pp.load_manifest(out)
    r = _pre(make_b0, reference_grid, fs_dir, out, 18)
    assert r.computed_stages == STAGES
    assert any("not usable" in w for w in r.manifest["warnings"])


def test_licence_passed_to_tools(make_b0, reference_grid, fs_dir, tmp_path, monkeypatch):
    """mri_convert reads FS_LICENSE: a licence given as an argument must reach it."""
    monkeypatch.delenv("FS_LICENSE", raising=False)
    monkeypatch.delenv("FREESURFER_HOME", raising=False)
    lic = tmp_path / "licence.txt"
    lic.write_text("x\n")
    runner = FakeRunner()
    r = _pre(make_b0, reference_grid, fs_dir, tmp_path / "pre", 18, runner=runner, fs_license=lic)
    assert runner.env()["FS_LICENSE"] == str(lic.resolve())
    assert str(lic) not in json.dumps(r.manifest)
