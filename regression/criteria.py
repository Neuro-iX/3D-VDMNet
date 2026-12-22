"""Acceptance criteria for comparisons with reference outputs of the original implementation.

Where the computation is deterministic the comparison is bitwise. Otherwise the tolerances are
about twice the run-to-run variation of the original code in its original environment; they are
not to be widened to make a comparison pass.

The package suite (99th-percentile normalisation, external-cohort references) and the in-domain
suite (stored normalised tensors) are reported separately.
"""
import numpy as np
import nibabel as nib

HEADER_SKIP = {"descrip", "aux_file"}          # writer strings (tool build), not geometry

TIER2 = {
    "vdm_max_abs_mm": {"cuda": 0.02, "cpu": 0.05},
    "vdm_mean_abs_nonzero_mm": {"cuda": 1e-3, "cpu": 1.5e-3},
    "b0c_max_rel": 5e-3,
}


def header_diff(a, b):
    ha, hb = nib.load(str(a)).header, nib.load(str(b)).header
    return sorted(k for k in ha.keys() if k not in HEADER_SKIP and
                  not np.array_equal(ha[k], hb[k], equal_nan=ha[k].dtype.kind == "f"))


def data(p):
    return np.asarray(nib.load(str(p)).dataobj)


def bitwise(a, b) -> bool:
    return bool(np.array_equal(data(a), data(b)))


def compare_vdm(pkg, ref, device: str) -> dict:
    v, r = data(pkg).astype(np.float64), data(ref).astype(np.float64)
    nz = r != 0
    d = np.abs(v - r)
    res = {"bitwise": bool(np.array_equal(v, r)), "max_abs_mm": float(d.max()),
           "mean_abs_nonzero_mm": float(d[nz].mean()) if nz.any() else 0.0,
           "p99_abs_nonzero_mm": float(np.percentile(d[nz], 99)) if nz.any() else 0.0,
           "zero_pattern_equal": bool(np.array_equal(v == 0, r == 0)), "header_diff": header_diff(pkg, ref)}
    res["pass"] = (res["max_abs_mm"] <= TIER2["vdm_max_abs_mm"][device]
                   and res["mean_abs_nonzero_mm"] <= TIER2["vdm_mean_abs_nonzero_mm"][device]
                   and res["zero_pattern_equal"] and not res["header_diff"])
    return res


def compare_b0c(pkg, ref) -> dict:
    v, r = data(pkg).astype(np.float64), data(ref).astype(np.float64)
    res = {"bitwise": bool(np.array_equal(v, r)), "max_rel": float(np.abs(v - r).max() / np.abs(r).max()),
           "nonzero_pattern_equal": bool(np.array_equal(v != 0, r != 0)),
           "header_diff": header_diff(pkg, ref)}
    res["pass"] = res["max_rel"] <= TIER2["b0c_max_rel"] and res["nonzero_pattern_equal"] and not res["header_diff"]
    return res
