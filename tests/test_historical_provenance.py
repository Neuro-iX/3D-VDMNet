"""The copied scientific code must not change.

Hashes are sha256(ast.dump(node)) of each top-level definition, recorded when the modules were
copied (Python 3.12 AST). A failure means that code in vdmnet.historical was edited.
"""
import ast
import hashlib
from pathlib import Path

import vdmnet.historical as H

EXPECTED = {
    ("model.py", "ResidualBlock"): "9250b997b13886137130e81415b689be7da10c2f39d586c0cd63b7006f6adc65",
    ("model.py", "UNetSimple"): "9f8e58e1757f98f2f22bfecaf700f88acc73776a4e21a0e223f33c1b2574e2c0",
    ("warp.py", "apply_vdm_to_volume"): "d86be1411238733a927d5f774ed319045bcd8df1ff2baac265674ac56faceaca",
    ("warp.py", "compute_Jacobian_field"): "ca9a3a93c436ee0bf5cbfffa9feafbdd0e054ce58dd649d27ec1a76595a6ea3c",
    ("layout.py", "_prep"): "e533ab30e0901fe580f8a23a7de4f594c11ea4b1651ad3e00433714526cead51",
    ("layout.py", "_to_nifti_vol"): "7f3c95bedc5299b3880cda36c51e01c6bfaee1738d5c1c02e0ffde77910193aa",
    ("layout.py", "_apply_geometry"): "c6a0be415f68216afd1828e5f04747c938f9a1470f007b55f153f1b77462a2e4",
    ("constants.py", "VOXEL_SIZE_Y"): "620f0dbce7bdb42839e6ff30985ff679402186ac479d1709187b966865931147",
    ("constants.py", "READ_OUT_TIME"): "ba0914f80ac3054f3f1b8533c806d5d13055de380d2451305986964edf9ad257",
    ("constants.py", "NIMH_GRID_SHAPE"): "3ed91efa68d7e68689b4999ec6eaba55213665534a19adce580234f3ed7d306b",
    ("constants.py", "NIMH_GRID_ZOOMS"): "da919ce4491e820d4cdd0a1283914ee9b1ae834905075bc75f3d4ab96c112068",
    ("constants.py", "NIMH_GRID_AXCODES"): "7e97a21d17c2924b75e7c66c6e8b520e4834746cbf569c9853c6d1616c463680",
}


def _defs(fname):
    tree = ast.parse((Path(H.__file__).parent / fname).read_text())
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign):
            out[ast.unparse(n.targets[0])] = n
    return out


def test_ast_hashes_unchanged():
    for (fname, name), digest in EXPECTED.items():
        node = _defs(fname)[name]
        assert hashlib.sha256(ast.dump(node).encode()).hexdigest() == digest, (fname, name)


def test_no_unexpected_definitions():
    for fname in ("model.py", "warp.py", "layout.py", "constants.py"):
        expected = {n for f, n in EXPECTED if f == fname}
        assert set(_defs(fname)) == expected, fname


def test_constants_values():
    from vdmnet.historical.constants import NIMH_GRID_SHAPE, NIMH_GRID_ZOOMS, READ_OUT_TIME, VOXEL_SIZE_Y
    assert VOXEL_SIZE_Y == 1.8125
    assert READ_OUT_TIME == 0.040356
    assert NIMH_GRID_SHAPE == (128, 128, 80)
    assert NIMH_GRID_ZOOMS == (1.8125, 1.8125, 2.0)


def _without_docstrings(node):
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:]
    return ast.unparse(node)


def test_same_code_as_training_script():
    """In a source checkout, the copies match training/train_and_evaluate.py (docstrings aside)."""
    import pytest
    script = Path(H.__file__).resolve().parents[3] / "training" / "train_and_evaluate.py"
    if not script.is_file():
        pytest.skip("training script not available (installed package)")
    tree = ast.parse(script.read_text())
    ref = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    ref["compute_Jacobian_field"] = ref["compute_jacobian_field"]   # renamed in the public script
    for fname in ("model.py", "warp.py", "layout.py"):
        for name, node in _defs(fname).items():
            other = ref[name]
            if name == "compute_Jacobian_field":
                other.name = name
            assert _without_docstrings(node) == _without_docstrings(other), (fname, name)
