"""Displacement of a volume along the phase-encoding axis and Jacobian intensity factor.

Copied without modification from training/train_and_evaluate.py, the script that trained
the released model (where the Jacobian function is
named compute_jacobian_field). Do not edit: tests/test_historical_provenance.py checks every
definition against its recorded AST hash.
"""
import torch
import torch.nn.functional as F


def apply_vdm_to_volume(b0_volume, vdm_volume, voxel_size_y, device):
    """
    b0_volume  : [B, 1, D, H, W]
    vdm_volume : [B, 1, D, H, W]  displacement in mm along H
    Returns    : [B, 1, D, H, W]
    """
    B, C, D, H, W = b0_volume.shape
    assert vdm_volume.shape == (B, 1, D, H, W), \
        f"VDM must be [B,1,D,H,W], got {vdm_volume.shape}"

    d_lin = torch.linspace(-1, 1, D, device=device)
    h_lin = torch.linspace(-1, 1, H, device=device)
    w_lin = torch.linspace(-1, 1, W, device=device)
    grid_d, grid_h, grid_w = torch.meshgrid(d_lin, h_lin, w_lin, indexing='ij')

    base_grid = torch.stack((grid_w, grid_h, grid_d), dim=-1).unsqueeze(0)
    base_grid = base_grid.expand(B, -1, -1, -1, -1)

    dy = vdm_volume[:, 0, ...]
    dy_norm = dy / (H * voxel_size_y / 2.0)

    warped_grid = base_grid.clone()
    warped_grid[..., 1] = base_grid[..., 1] - dy_norm
    warped_grid = torch.clamp(warped_grid, -1.0, 1.0)

    return F.grid_sample(
        b0_volume,
        warped_grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True
    )


def compute_Jacobian_field(VDM_volume, voxel_size_y):
    """VDM_volume: [B, 1, D, H, W], Jacobian [B, 1, D, H, W]"""
    dy = (VDM_volume[:,:,:,1:,:] - VDM_volume[:,:,:,:-1,:]) / voxel_size_y
    dy = F.pad(dy, (0,0,0,1,0,0), mode='replicate')
    return torch.clamp(1.-dy, min=0.1)
