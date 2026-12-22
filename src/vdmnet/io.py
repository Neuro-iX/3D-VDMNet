"""Input checks and small file helpers.

Accepted b0, the convention of every b0 used in the study:

* one 3D b0 volume showing the stretching distortion, selected visually by the user;
* phase encoding along the second voxel axis, BIDS PhaseEncodingDirection "j", whatever the
  AP/PA label of the series. No JSON sidecar is needed: as in the study, the b0 is the image the
  user selected visually. If a BIDS sidecar is next to the b0 and gives another direction, the
  b0 is rejected;
* voxel order LAS or RAS. Resampling to the NIMH grid with FLIRT (-applyxfm, identity) keeps the
  second and third axes and turns RAS into LAS. Other orientations are rejected; images are never
  reoriented or flipped.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from .historical.constants import NIMH_GRID_AXCODES, NIMH_GRID_SHAPE, NIMH_GRID_ZOOMS

SUPPORTED_AXCODES = {("L", "A", "S"), ("R", "A", "S")}
SUPPORTED_PED = "j"


class InputError(ValueError):
    pass


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def nifti_stem(path) -> Path:
    p = Path(path)
    name = p.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return p.with_name(name[: -len(ext)])
    raise InputError(f"{path}: expected a NIfTI file (.nii or .nii.gz)")


def find_sidecar(path) -> Path | None:
    js = nifti_stem(path).with_suffix(".json")
    return js if js.is_file() else None


def _load(path, what):
    p = Path(path)
    if not p.is_file():
        raise InputError(f"{what} not found: {p}")
    nifti_stem(p)
    try:
        return nib.load(str(p))
    except Exception as e:                                         # pragma: no cover
        raise InputError(f"{what} {p} could not be read as NIfTI: {e}") from e


def is_on_nimh_grid(img) -> bool:
    """True if the image is already on the NIMH grid (it is then used without resampling)."""
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return (tuple(img.shape) == NIMH_GRID_SHAPE
            and np.allclose(zooms, NIMH_GRID_ZOOMS, rtol=0, atol=1e-4)
            and tuple(nib.aff2axcodes(img.affine)) == NIMH_GRID_AXCODES)


def check_b0(path) -> dict:
    """Check the selected b0 and return a record for the manifest."""
    img = _load(path, "b0")
    if img.ndim != 3:
        raise InputError(
            f"b0 {path} has shape {img.shape}; a single 3D b0 volume is required. "
            "Extract the selected volume first, e.g. `fslroi dwi.nii.gz b0.nii.gz <index> 1`.")
    ax = tuple(nib.aff2axcodes(img.affine))
    if ax not in SUPPORTED_AXCODES:
        raise InputError(
            f"b0 {path} is stored in {''.join(ax)} orientation; LAS or RAS is required, with "
            "phase encoding along the second voxel axis. Images are not reoriented, because "
            "reorientation can change the phase-encoding axis or its sign.")
    rec = {"path": str(Path(path).resolve()), "shape": list(img.shape),
           "zooms": [float(z) for z in img.header.get_zooms()[:3]], "axcodes": "".join(ax),
           "on_nimh_grid": is_on_nimh_grid(img)}
    sidecar = find_sidecar(path)
    ped = None
    if sidecar is not None:
        try:
            ped = json.loads(sidecar.read_text()).get("PhaseEncodingDirection")
        except json.JSONDecodeError as e:
            raise InputError(f"BIDS sidecar {sidecar} is not valid JSON: {e}") from e
    if ped is not None:
        if ped != SUPPORTED_PED:
            raise InputError(
                f"{sidecar} gives PhaseEncodingDirection '{ped}', but 3D-VDMNet expects "
                f"'{SUPPORTED_PED}' (phase encoding along the second voxel axis). All "
                "b0 images used in the study had 'j', whatever their AP/PA label. See the README "
                "section on selecting the input b0.")
        rec["phase_encoding"] = {"value": ped, "source": f"BIDS sidecar {sidecar.name}"}
    else:
        rec["phase_encoding"] = {"value": None,
                                 "source": "not given; b0 selected visually by the user"}
    return rec


def check_t1(path) -> dict:
    img = _load(path, "T1")
    if img.ndim != 3:
        raise InputError(f"T1 {path} has shape {img.shape}; a single 3D T1-weighted image is required.")
    return {"path": str(Path(path).resolve()), "shape": list(img.shape),
            "zooms": [float(z) for z in img.header.get_zooms()[:3]],
            "axcodes": "".join(nib.aff2axcodes(img.affine))}


def check_reference_grid(path) -> dict:
    img = _load(path, "NIMH reference grid")
    if not is_on_nimh_grid(img):
        raise InputError(f"{path} does not have the NIMH grid geometry "
                         f"{NIMH_GRID_SHAPE}, {NIMH_GRID_ZOOMS} mm, LAS.")
    return {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}


def copy_as_nifti_gz(src, dst) -> None:
    """Copy a NIfTI unchanged (bytes); .nii is gzip-compressed without touching the data."""
    src, dst = Path(src), Path(dst)
    if src.name.endswith(".nii.gz"):
        shutil.copyfile(src, dst)
    else:
        with open(src, "rb") as fi, gzip.open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)


def write_json(path, obj) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    tmp.replace(path)


def read_json(path) -> dict:
    return json.loads(Path(path).read_text())
