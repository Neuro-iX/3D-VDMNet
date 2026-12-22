"""3D-VDMNet inference.

The network predicts a voxel displacement map (VDM, mm) from a distorted b0 and a T1-weighted
image of the same subject. The corrected b0 is computed from the VDM by spatial warping and
Jacobian intensity correction; a field map in Hz can be derived for FSL EDDY.

    import vdmnet
    vdmnet.preprocess(b0="b0.nii.gz", t1="T1.nii.gz", mask_dilation=18, out_dir="pre/")
    vdmnet.infer(preproc_dir="pre/", out_dir="results/")
    # or both steps at once
    vdmnet.predict(b0="b0.nii.gz", t1="T1.nii.gz", mask_dilation=18, out_dir="results/")
"""
from ._version import __version__
from .pipeline import infer, predict, preprocess
from .weights import load_model

__all__ = ["__version__", "preprocess", "infer", "predict", "load_model"]
