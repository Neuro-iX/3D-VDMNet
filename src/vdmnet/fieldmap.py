"""Field map in Hz for FSL EDDY, derived from the predicted VDM.

Same conversion as the EDDY scripts of the study:

    scale=$(awk -v rt=0.040356 -v vy=1.8125 'BEGIN{printf "%.10f", rt*vy}')   # 0.0731452500
    fslmaths <vdm_mm> -div "$scale" <fieldmap_hz>

The NIMH readout time and phase-encoding voxel size are used for every dataset, so the result is
not a calibrated field map of an arbitrary acquisition. EDDY must be run on DWI data resampled
to the NIMH grid with the matching acquisition parameters (readout time 0.040356 s).
"""
from __future__ import annotations

from .historical.constants import READ_OUT_TIME, VOXEL_SIZE_Y

# the string printed by awk printf "%.10f" for 0.040356 * 1.8125
SCALE_STRING = "%.10f" % (READ_OUT_TIME * VOXEL_SIZE_Y)
assert SCALE_STRING == "0.0731452500"


def fieldmap_command(vdm_mm_path, out_path, fslmaths="fslmaths") -> list[str]:
    return [fslmaths, str(vdm_mm_path), "-div", SCALE_STRING, str(out_path)]


def eddy_acqp_lines() -> dict:
    """EDDY acquisition-parameter lines used with ``fieldmap_hz`` in the study."""
    return {
        "dwi_phase_encoding_j": f"0 1 0 {READ_OUT_TIME}",
        "dwi_phase_encoding_j-": f"0 -1 0 {READ_OUT_TIME}",
        "note": ("Historical convention: the DWI series is resampled to the NIMH grid and the "
                 "readout time 0.040356 s is used for every dataset; the sign follows the "
                 "phase-encoding direction of the DWI series passed to EDDY."),
    }


def make_fieldmap(vdm_mm_path, out_path, runner) -> list[str]:
    """Run the fslmaths conversion with ``runner``; returns the command."""
    cmd = fieldmap_command(vdm_mm_path, out_path, fslmaths=runner.tool("fslmaths"))
    runner.run(cmd)
    return cmd
