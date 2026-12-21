#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from torch.nn import functional as F


def rotation_matrix(angles):
    roll, pitch, yaw = angles.unbind(dim=1)
    cr, sr = roll.cos(), roll.sin()
    cp, sp = pitch.cos(), pitch.sin()
    cy, sy = yaw.cos(), yaw.sin()
    one, zero = torch.ones_like(roll), torch.zeros_like(roll)

    def matrix(*entries):
        return torch.stack(entries, dim=1).reshape(-1, 3, 3)

    rx = matrix(one, zero, zero, zero, cr, -sr, zero, sr, cr)
    ry = matrix(cp, zero, sp, zero, one, zero, -sp, zero, cp)
    rz = matrix(cy, -sy, zero, sy, cy, zero, zero, zero, one)
    return rz @ (ry @ rx)


def _project(xyz, center, basis, offset, field):
    local = (xyz - (center + offset @ basis.T)) @ basis
    direction = local / (local.norm(dim=1, keepdim=True) + 1e-7)
    x, y, z = direction.unbind(dim=1)
    lon = torch.atan2(x + 1e-8, z + 1e-8) / torch.pi
    lat = torch.atan2(y, torch.sqrt(x**2 + z**2) + 1e-8) / (torch.pi / 2)
    grid = torch.stack((lon, lat), dim=-1)[None, None]
    angles = F.grid_sample(field[:, :3], grid, padding_mode="border",
                           align_corners=False)[0, :, 0].T
    rotated = (local.unsqueeze(1) @ rotation_matrix(angles)).squeeze(1)
    return rotated @ basis.T + center, lat[:, None]


def refine_points(xyz, center, reference, gap, front_grid, back_grid):
    """Return both world-space projections and normalized front latitude."""
    basis = torch.as_tensor(reference, device=xyz.device, dtype=xyz.dtype)[:3, :3]
    front, latitude = _project(xyz, center, basis, torch.zeros_like(gap[:1, :3]), front_grid)
    back, _ = _project(xyz, center, -basis, gap[1:2, :3], back_grid)
    return front, back, latitude


def merge_panorama(front, back):
    """Combine two CHW renders in the reference camera orientation."""
    width = front.shape[-1]
    aligned = torch.cat((back[..., -width // 2:], back[..., :width // 2]), dim=-1).flip(1)
    left, right = width // 4, 3 * width // 4
    return torch.cat((aligned[..., :left], front[..., left:right], aligned[..., right:]), dim=-1)
