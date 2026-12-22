"""Preprocessing of the b0 and T1, with a checked cache of intermediate results.

The commands and options are those of the study's preprocessing scripts
(preprocessing/{internal,external}/<cohort>/):

  01 b0 on the NIMH grid   used as is if already on the grid, otherwise
                           flirt -in b0 -ref <NIMH grid> -out b0_nimhgrid -applyxfm
  02 FastSurfer            run_fastsurfer.sh --sid --sd --t1 --fs_license --parallel --3T --seg_only;
                           mri_convert mask.mgz mask.nii.gz; mri_convert orig_nu.mgz orig_nu.nii.gz
  03 registration          flirt -in orig_nu -ref b0_nimhgrid -out t1_in_b0 -omat t1_to_b0.mat -dof 6
  04 masks                 flirt -in mask -ref b0 -init mat -applyxfm -interp nearestneighbour;
                           fslmaths mask -dilM (N times) -bin, then the same transform
  05 network inputs        fslmaths t1_in_b0 -mas dilated_b0 t1_masked;
                           fslmaths b0 -mas dilated_b0 b0_masked

Only the dilated mask and step 05 depend on N. Each step is keyed by the SHA-256 of its inputs,
its parameters and the tool versions, and is reused only if the key matches and its recorded
outputs are unchanged, so changing N recomputes only the files that depend on it.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import io as vio
from ._version import __version__
from .tools import (VALIDATED, ToolRunner, fastsurfer_command, fastsurfer_launcher,
                    fastsurfer_version_from_output, fsl_version, mri_convert_version)

MANIFEST = "vdmnet_preproc.json"
FORMAT = 1
FS_SID = "vdmnet_t1"

# network-input files (relative to the preprocessing directory)
B0_GRID = "01_b0/b0_nimhgrid.nii.gz"
FS_DIR = "02_fastsurfer"
ORIG_NU_MGZ = f"{FS_DIR}/{FS_SID}/mri/orig_nu.mgz"
MASK_MGZ = f"{FS_DIR}/{FS_SID}/mri/mask.mgz"
BUILD_LOG = f"{FS_DIR}/{FS_SID}/scripts/build.log"
ORIG_NU = f"{FS_DIR}/orig_nu.nii.gz"
MASK_T1 = f"{FS_DIR}/mask.nii.gz"
MAT = "03_registration/t1_to_b0.mat"
T1_IN_B0 = "03_registration/t1_in_b0.nii.gz"
BRAINMASK_B0 = "04_masks/brainmask_b0.nii.gz"
DILMASK_T1 = "04_masks/brainmask_dil_t1.nii.gz"
DILMASK_B0 = "04_masks/brainmask_dil_b0.nii.gz"
B0_MASKED = "05_masked/b0_masked.nii.gz"
T1_MASKED = "05_masked/t1_masked.nii.gz"
QC_CMD = "qc/fsleyes_command.txt"

NETWORK_INPUTS = {"b0_masked": B0_MASKED, "t1_masked": T1_MASKED,
                  "dilated_mask": DILMASK_B0, "brain_mask": BRAINMASK_B0}


class PreprocessError(RuntimeError):
    pass


@dataclass
class PreprocessResult:
    out_dir: Path
    manifest: dict
    reused_stages: list
    computed_stages: list

    @property
    def files(self) -> dict:
        return {k: self.out_dir / v for k, v in NETWORK_INPUTS.items()}


# --------------------------------------------------------------------------------------------
REFERENCE_GRID_NAME = "nimh_reference_grid.nii.gz"
REFERENCE_GRID_SHA256 = "0a1dc48f2dd5b051e29ed3137a8c6ac7df5529ba453063cd3076c5ebb749606b"


def bundled_reference_grid() -> Path:
    """Geometry of the NIMH grid (zero image) shipped with the package, checked by SHA-256."""
    from importlib.resources import files
    p = Path(str(files("vdmnet") / "resources" / REFERENCE_GRID_NAME))
    if not p.is_file():
        raise PreprocessError(f"Reference grid file missing from the installation: {p}")
    if vio.sha256_file(p) != REFERENCE_GRID_SHA256:
        raise PreprocessError(f"Reference grid file {p} is damaged (SHA-256 mismatch); reinstall vdmnet.")
    return p


def resolve_reference_grid(path=None) -> Path:
    """The bundled NIMH grid, or ``path`` (Python API only, for comparisons with other files)."""
    return Path(path) if path else bundled_reference_grid()


def resolve_fs_license(fs_license=None) -> Path | None:
    for cand in (fs_license, os.environ.get("FS_LICENSE"),
                 (Path(os.environ["FREESURFER_HOME"]) / "license.txt")
                 if os.environ.get("FREESURFER_HOME") else None):
        if cand and Path(cand).is_file():
            return Path(cand).resolve()
    if fs_license:
        raise PreprocessError(f"FreeSurfer licence file not found: {fs_license}")
    return None


def _key(stage: str, params: dict, inputs: dict, tools: dict) -> str:
    blob = json.dumps({"stage": stage, "params": params, "inputs": inputs, "tools": tools},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class _Stages:
    """Runs stages in order with key/output verification and records them in the manifest."""

    def __init__(self, out_dir: Path, manifest: dict, runner: ToolRunner):
        self.d, self.m, self.r = out_dir, manifest, runner
        self.reused, self.computed = [], []

    def sha(self, rel):
        return vio.sha256_file(self.d / rel)

    def _valid(self, name, key):
        st = self.m.get("stages", {}).get(name)
        if not st or st.get("key") != key or st.get("status") != "complete":
            return False
        for rel, digest in st.get("outputs", {}).items():
            p = self.d / rel
            if not p.is_file() or vio.sha256_file(p) != digest:
                return False
        return True

    def run(self, name, params, inputs, tools, outputs, fn):
        key = _key(name, params, inputs, tools)
        if self._valid(name, key):
            self.reused.append(name)
            return
        for rel in outputs:                                  # never leave stale outputs behind
            p = self.d / rel
            if p.is_file():
                p.unlink()
        self.m.setdefault("stages", {})[name] = {"status": "running", "key": key}
        self.m["complete"] = False
        _save(self.d, self.m)
        start = len(self.r.history)
        fn()
        missing = [rel for rel in outputs if not (self.d / rel).is_file()]
        if missing:
            raise PreprocessError(f"Stage {name} did not produce {missing}")
        self.m["stages"][name] = {"status": "complete", "key": key, "params": params,
                                  "inputs": inputs, "tools": tools,
                                  "commands": self.r.history[start:],
                                  "outputs": {rel: self.sha(rel) for rel in outputs}}
        _save(self.d, self.m)
        self.computed.append(name)


def _save(out_dir: Path, manifest: dict):
    manifest["updated"] = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    vio.write_json(out_dir / MANIFEST, manifest)


def load_manifest(preproc_dir) -> dict:
    p = Path(preproc_dir) / MANIFEST
    if not p.is_file():
        raise PreprocessError(f"{preproc_dir} is not a vdmnet preprocessing directory "
                              f"({MANIFEST} missing). Run `vdmnet preprocess` first.")
    try:
        m = vio.read_json(p)
    except ValueError as e:
        raise PreprocessError(f"{p} is not readable ({e}). Re-run `vdmnet preprocess`.") from None
    if not isinstance(m, dict) or m.get("format") != FORMAT:
        raise PreprocessError(f"{p}: unsupported manifest format. Re-run `vdmnet preprocess`.")
    return m


def verify_for_inference(preproc_dir) -> dict:
    """Refuse stale, incomplete or modified preprocessing outputs."""
    d = Path(preproc_dir)
    m = load_manifest(d)
    if not m.get("complete"):
        raise PreprocessError(f"Preprocessing in {d} is incomplete. Re-run `vdmnet preprocess`.")
    recorded = {}
    for st in m.get("stages", {}).values():
        recorded.update(st.get("outputs", {}))
    for name, rel in NETWORK_INPUTS.items():
        p = d / rel
        if rel not in recorded:
            raise PreprocessError(f"{rel} is not recorded in {MANIFEST}; re-run `vdmnet preprocess`.")
        if not p.is_file():
            raise PreprocessError(f"Missing preprocessing output {p}; re-run `vdmnet preprocess`.")
        if vio.sha256_file(p) != recorded[rel]:
            raise PreprocessError(f"{p} was modified after preprocessing (SHA-256 mismatch); "
                                  "re-run `vdmnet preprocess`.")
    return m


# --------------------------------------------------------------------------------------------
def run_preprocessing(b0, t1, mask_dilation: int, out_dir, fs_license=None,
                      reference_grid=None, fastsurfer_dir=None,
                      runner: ToolRunner | None = None) -> PreprocessResult:
    """Run (or reuse) the historical preprocessing for one b0/T1 pair.

    ``fastsurfer_dir``: optional existing FastSurfer subject directory (``mri/orig_nu.mgz``,
    ``mri/mask.mgz``, ``scripts/build.log``) to use instead of running FastSurfer.
    """
    if not isinstance(mask_dilation, int) or isinstance(mask_dilation, bool) or mask_dilation < 1:
        raise PreprocessError("mask_dilation must be an integer >= 1 (number of fslmaths -dilM passes)")
    runner = runner or ToolRunner()
    b0, t1 = Path(b0).resolve(), Path(t1).resolve()
    d = Path(out_dir).resolve()
    d.mkdir(parents=True, exist_ok=True)

    b0_rec = vio.check_b0(b0)
    t1_rec = vio.check_t1(t1)
    ref = resolve_reference_grid(reference_grid)
    ref_rec = vio.check_reference_grid(ref)
    ref_rec["bundled"] = ref_rec["sha256"] == REFERENCE_GRID_SHA256
    b0_rec["sha256"] = vio.sha256_file(b0)
    t1_rec["sha256"] = vio.sha256_file(t1)

    flirt, fslmaths = runner.tool("flirt"), runner.tool("fslmaths")
    mri_convert = runner.tool("mri_convert")
    tools = {"fsl": fsl_version(), "mri_convert": mri_convert_version()}

    m, discarded = {}, None
    if (d / MANIFEST).is_file():
        try:
            m = load_manifest(d)
        except PreprocessError as e:                    # unreadable or other format: start afresh
            discarded = f"existing {MANIFEST} not usable ({e}); all stages recomputed"
    m.update({"format": FORMAT, "vdmnet_version": __version__,
              "inputs": {"b0": b0_rec, "t1": t1_rec}, "reference_grid": ref_rec,
              "mask_dilation": mask_dilation, "phase_encoding": b0_rec["phase_encoding"],
              "tools": tools, "network_inputs": NETWORK_INPUTS, "warnings": []})
    if discarded:
        m["warnings"].append(discarded)
    if not ref_rec["bundled"]:
        m["warnings"].append(f"reference grid {ref} is not the bundled NIMH grid file")
    m.setdefault("created", _dt.datetime.now().astimezone().isoformat(timespec="seconds"))
    S = _Stages(d, m, runner)
    for sub in ("01_b0", FS_DIR, "03_registration", "04_masks", "05_masked", "qc"):
        (d / sub).mkdir(exist_ok=True)

    # 01 -- b0 on the NIMH grid -------------------------------------------------------------
    def s01():
        if b0_rec["on_nimh_grid"]:
            vio.copy_as_nifti_gz(b0, d / B0_GRID)
            runner.history.append(f"# b0 already on the NIMH grid: copied unchanged to {B0_GRID}")
        else:
            runner.run([flirt, "-in", b0, "-ref", ref, "-out", d / B0_GRID, "-applyxfm"])
    S.run("01_b0_nimh_grid",
          {"method": "as-is (on NIMH grid)" if b0_rec["on_nimh_grid"] else "flirt -applyxfm (identity)"},
          {"b0": b0_rec["sha256"], "reference_grid": ref_rec["sha256"]},
          {"fsl": tools["fsl"]}, [B0_GRID], s01)

    # 02 -- FastSurfer + conversion ---------------------------------------------------------
    # mri_convert also needs the licence; it reads FS_LICENSE.
    lic = resolve_fs_license(fs_license)
    if lic is not None:
        runner.extra_env["FS_LICENSE"] = str(lic)
    if fastsurfer_dir:
        src = Path(fastsurfer_dir)
        src_files = {ORIG_NU_MGZ: src / "mri" / "orig_nu.mgz", MASK_MGZ: src / "mri" / "mask.mgz",
                     BUILD_LOG: src / "scripts" / "build.log"}
        for p in src_files.values():
            if not p.is_file():
                raise PreprocessError(f"FastSurfer output not found: {p}")
        fs_params = {"source": "existing FastSurfer output",
                     "files": {k: vio.sha256_file(v) for k, v in src_files.items()}}

        def s02():
            for rel, p in src_files.items():
                (d / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, d / rel)
                runner.history.append(f"# copied {p} -> {rel}")
        fs_tools = {}
    else:
        launcher = fastsurfer_launcher()
        fs_params = {"source": "run_fastsurfer.sh", "flags": ["--parallel", "--3T", "--seg_only"],
                     "launcher": launcher}
        fs_tools = {}

        def s02():
            if lic is None:
                raise PreprocessError("A FreeSurfer licence is required to run FastSurfer: "
                                      "use --fs-license FILE or set FS_LICENSE.")
            sd = d / FS_DIR
            if (sd / FS_SID).exists():
                shutil.rmtree(sd / FS_SID)
            runner.run(fastsurfer_command(t1, sd, FS_SID, lic))
    S.run("02_fastsurfer", fs_params, {"t1": t1_rec["sha256"]}, fs_tools,
          [ORIG_NU_MGZ, MASK_MGZ, BUILD_LOG], s02)
    fs_version = fastsurfer_version_from_output(d / FS_DIR / FS_SID)
    tools["fastsurfer"] = fs_version
    if fs_version != VALIDATED["fastsurfer"]:
        m.setdefault("warnings", []).append(
            f"FastSurfer version {fs_version} differs from the validated {VALIDATED['fastsurfer']}")

    def s02b():
        runner.run([mri_convert, d / MASK_MGZ, d / MASK_T1])
        runner.run([mri_convert, d / ORIG_NU_MGZ, d / ORIG_NU])
    S.run("02_mgz_to_nifti", {}, {"mask.mgz": S.sha(MASK_MGZ), "orig_nu.mgz": S.sha(ORIG_NU_MGZ)},
          {"mri_convert": tools["mri_convert"]}, [MASK_T1, ORIG_NU], s02b)

    # 03 -- rigid T1 -> b0 registration ------------------------------------------------------
    def s03():
        runner.run([flirt, "-in", d / ORIG_NU, "-ref", d / B0_GRID, "-out", d / T1_IN_B0,
                    "-omat", d / MAT, "-dof", "6"])
    S.run("03_registration", {"dof": 6}, {"orig_nu": S.sha(ORIG_NU), "b0": S.sha(B0_GRID)},
          {"fsl": tools["fsl"]}, [T1_IN_B0, MAT], s03)

    # 04 -- masks ----------------------------------------------------------------------------
    def nn_transform(src, dst):
        runner.run([flirt, "-in", d / src, "-ref", d / B0_GRID, "-init", d / MAT,
                    "-applyxfm", "-interp", "nearestneighbour", "-out", d / dst])

    S.run("04_brain_mask", {"interp": "nearestneighbour"},
          {"mask": S.sha(MASK_T1), "b0": S.sha(B0_GRID), "mat": S.sha(MAT)},
          {"fsl": tools["fsl"]}, [BRAINMASK_B0], lambda: nn_transform(MASK_T1, BRAINMASK_B0))

    def s04d():
        runner.run([fslmaths, d / MASK_T1] + ["-dilM"] * mask_dilation + ["-bin", d / DILMASK_T1])
        nn_transform(DILMASK_T1, DILMASK_B0)
    S.run("04_dilated_mask", {"mask_dilation": mask_dilation, "interp": "nearestneighbour"},
          {"mask": S.sha(MASK_T1), "b0": S.sha(B0_GRID), "mat": S.sha(MAT)},
          {"fsl": tools["fsl"]}, [DILMASK_T1, DILMASK_B0], s04d)

    # 05 -- masked network inputs ------------------------------------------------------------
    def s05():
        runner.run([fslmaths, d / T1_IN_B0, "-mas", d / DILMASK_B0, d / T1_MASKED])
        runner.run([fslmaths, d / B0_GRID, "-mas", d / DILMASK_B0, d / B0_MASKED])
    S.run("05_masked_inputs", {},
          {"t1_in_b0": S.sha(T1_IN_B0), "b0": S.sha(B0_GRID), "dilated_mask": S.sha(DILMASK_B0)},
          {"fsl": tools["fsl"]}, [T1_MASKED, B0_MASKED], s05)

    # QC command ------------------------------------------------------------------------------
    (d / QC_CMD).write_text(
        f"cd {d}\n"
        f"fsleyes {B0_GRID} {T1_IN_B0} -a 50 {BRAINMASK_B0} -cm red -a 40 "
        f"{DILMASK_B0} -cm blue -a 30 &\n")

    stale = [s for s in m.get("stages", {}) if s not in {
        "01_b0_nimh_grid", "02_fastsurfer", "02_mgz_to_nifti", "03_registration",
        "04_brain_mask", "04_dilated_mask", "05_masked_inputs"}]
    for s in stale:
        del m["stages"][s]
    m["tools"] = tools
    m["complete"] = True
    _save(d, m)
    return PreprocessResult(d, m, S.reused, S.computed)
