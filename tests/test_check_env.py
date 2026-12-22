"""FSL row of `vdmnet check-env` (fake executables only)."""
from vdmnet import env


def fake_tools(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        exe = folder / name
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
    return folder


def fsl_row(monkeypatch, path_dir, fsldir=None):
    monkeypatch.setenv("PATH", str(path_dir))
    if fsldir is None:
        monkeypatch.delenv("FSLDIR", raising=False)
    else:
        monkeypatch.setenv("FSLDIR", str(fsldir))
    return next(r for r in env.collect() if r["component"].startswith("FSL"))


def test_fsl_on_path_without_fsldir(tmp_path, monkeypatch):
    row = fsl_row(monkeypatch, fake_tools(tmp_path / "bin", ["flirt", "fslmaths"]))
    assert row["status"] == "unknown"
    assert row["found"] == "available (version unknown)"


def test_fsl_version_verified(tmp_path, monkeypatch):
    fsldir = tmp_path / "fsl"
    fake_tools(fsldir / "bin", ["flirt", "fslmaths"])
    (fsldir / "etc").mkdir()
    (fsldir / "etc" / "fslversion").write_text("6.0.7.22:abcdef\n")
    row = fsl_row(monkeypatch, tmp_path / "empty", fsldir)
    assert (row["status"], row["found"]) == ("ok", "6.0.7.22")


def test_fsl_other_version_differs(tmp_path, monkeypatch):
    fsldir = tmp_path / "fsl"
    fake_tools(fsldir / "bin", ["flirt", "fslmaths"])
    (fsldir / "etc").mkdir()
    (fsldir / "etc" / "fslversion").write_text("6.0.5\n")
    row = fsl_row(monkeypatch, tmp_path / "empty", fsldir)
    assert (row["status"], row["found"]) == ("differs", "6.0.5")


def test_fsl_in_fsldir_without_version_file(tmp_path, monkeypatch):
    fsldir = tmp_path / "fsl"
    fake_tools(fsldir / "bin", ["flirt", "fslmaths"])
    row = fsl_row(monkeypatch, tmp_path / "empty", fsldir)
    assert row["status"] == "unknown"


def test_fsl_missing_executable_named(tmp_path, monkeypatch):
    row = fsl_row(monkeypatch, fake_tools(tmp_path / "bin", ["flirt"]))
    assert row["status"] == "MISSING"
    assert row["note"] == "not found: fslmaths"


def test_fsl_unknown_version_does_not_fail_report(tmp_path, monkeypatch):
    monkeypatch.setattr(env, "collect", lambda: [
        {"component": "FSL (flirt, fslmaths)", "found": "available (version unknown)",
         "validated": "6.0.7.22", "status": "unknown", "required": True, "note": ""}])
    text, ok = env.report()
    assert ok and "available (version unknown)" in text and not text.lstrip().startswith("ok")
