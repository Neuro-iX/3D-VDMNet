"""Constants of the NIMH acquisition used for every dataset in the study.

READ_OUT_TIME and VOXEL_SIZE_Y are copied without modification from
training/train_and_evaluate.py; do not edit them. The grid definition below describes the NIMH
reference grid on which all images are processed.
"""

VOXEL_SIZE_Y  = 1.8125
READ_OUT_TIME = 0.040356

# NIMH reference grid: voxels, voxel size (mm), voxel orientation
NIMH_GRID_SHAPE = (128, 128, 80)
NIMH_GRID_ZOOMS = (1.8125, 1.8125, 2.0)
NIMH_GRID_AXCODES = ("L", "A", "S")
