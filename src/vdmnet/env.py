"""``vdmnet check-env``: installed software and data files, with the versions used for validation."""
from __future__ import annotations

import os
import platform
import shutil

from .tools import VALIDATED, fastsurfer_launcher, fsl_version, mri_convert_version

PY_VALIDATED = {"python": "3.12", "torch": "2.5.1", "numpy": "1.26.4", "nibabel": "5.2.1"}


def fsl_missing(tools=("flirt", "fslmaths")) -> list[str]:
    """FSL executables found neither in ``$FSLDIR/bin`` nor on PATH (same search as preprocessing)."""
    fsldir = os.environ.get("FSLDIR")
    return [t for t in tools
            if not (shutil.which(t) or (fsldir and os.path.isfile(os.path.join(fsldir, "bin", t))))]


def collect() -> list[dict]:
    rows = []

    def add(name, found, validated=None, required=True, note="", status=None):
        ok = found is not None and (validated is None or str(found).startswith(validated))
        if status is None:
            status = "ok" if ok else ("MISSING" if found is None else "differs")
        if found is None and not required:
            status = "optional"
        rows.append({"component": name, "found": found, "validated": validated,
                     "status": status, "required": required, "note": note})

    add("python", platform.python_version(), PY_VALIDATED["python"])
    try:
        import torch
        add("torch", torch.__version__, PY_VALIDATED["torch"])
        cuda = torch.cuda.is_available()
        add("CUDA available", str(cuda), None, required=False,
            note=(f"CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}, "
                  f"{torch.cuda.get_device_name(0)}" if cuda else "CPU inference"))
    except ImportError:
        add("torch", None, PY_VALIDATED["torch"])
    import nibabel
    import numpy
    add("numpy", numpy.__version__, PY_VALIDATED["numpy"])
    add("nibabel", nibabel.__version__, PY_VALIDATED["nibabel"])

    missing = fsl_missing()
    version = fsl_version()
    if missing:
        add("FSL (flirt, fslmaths)", None, VALIDATED["fsl"], note="not found: " + ", ".join(missing))
    elif version is None:
        add("FSL (flirt, fslmaths)", "available (version unknown)", VALIDATED["fsl"],
            status="unknown", note="version not verified; it is read from $FSLDIR/etc/fslversion")
    else:
        add("FSL (flirt, fslmaths)", version, VALIDATED["fsl"])
    add("FreeSurfer mri_convert", mri_convert_version(), None)
    fs = fastsurfer_launcher()
    add("FastSurfer", (fs.get("image") or fs.get("script")) if fs else None, None,
        note=f"validated {VALIDATED['fastsurfer']}; version is read from its output and recorded")
    lic = os.environ.get("FS_LICENSE")
    add("FreeSurfer licence (FS_LICENSE)", lic if lic and os.path.isfile(lic) else None, None,
        required=False, note="or pass --fs-license FILE")

    from .preprocessing import resolve_reference_grid
    try:
        from .io import check_reference_grid
        ref = resolve_reference_grid()
        add("NIMH reference grid", check_reference_grid(ref)["sha256"][:16] + "...", None)
    except Exception as e:                                   # noqa: BLE001
        add("NIMH reference grid", None, None, note=str(e).split(".")[0])

    from .weights import WeightsError, find_weights
    try:
        p, digest, source = find_weights()
        add("model checkpoint", f"{source}: {p}", None, note="SHA-256 verified")
    except WeightsError:
        add("model checkpoint", None, None, note="see `vdmnet download-model`")
    return rows


def report() -> tuple[str, bool]:
    rows = collect()
    w = max(len(r["component"]) for r in rows)
    lines = []
    for r in rows:
        found = r["found"] if r["found"] is not None else "-"
        val = f" (validated {r['validated']})" if r["validated"] else ""
        note = f"  [{r['note']}]" if r["note"] else ""
        lines.append(f"{r['status']:>8}  {r['component']:<{w}}  {found}{val}{note}")
    ok = all(r["status"] != "MISSING" for r in rows if r["required"])
    return "\n".join(lines), ok
