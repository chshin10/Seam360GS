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


def refinement_active(step: int) -> bool:
    """Use one-based steps with opacity resets every 3000 steps."""
    if step < 200 or (step > 3000 and step % 3000 < 300):
        return False
    return step % 100 >= 25


def _variation(field):
    return (field[:, 1:, :] - field[:, :-1, :]).abs().sum() + (
        field[:, :, 1:] - field[:, :, :-1]
    ).abs().sum()


def regularize_pose(loss, gap, front, back, step, active, rotation_lr):
    """Set refinement flags after rendering, as in the training loop."""
    gap.requires_grad_(active and step >= 4000)
    front.requires_grad_(active)
    back.requires_grad_(active)
    if not active:
        return loss
    a, b = front[0, :3, :, :], back[0, :3, :, :]
    loss = loss + rotation_lr * (_variation(a[:, :, :]) + _variation(b[:, :, :]))
    h, w = a.shape[-2] // 4, a.shape[-1] // 8
    bias = sum(a[i, h:3*h, 3*w:5*w].sum().abs() for i in range(3))
    return loss + rotation_lr * bias


def reconstruction_l1(image, target, dataset: str):
    """Exclude the last 48 rows for 360Roam while retaining the full denominator."""
    error = image - target
    if dataset == "ricoh360":
        return error.abs().mean(), None
    if dataset != "360roam":
        raise ValueError(dataset)
    mask = torch.ones_like(target, dtype=torch.float32)
    mask[:, -48:, :] = 0.0
    return (error * mask).abs().mean(), mask


def image_loss(image, target, dataset):
    from fused_ssim import FusedSSIMMap

    l1, mask = reconstruction_l1(image, target, dataset)
    similarity = FusedSSIMMap.apply(0.01**2, 0.03**2, image[None], target[None], "same", True)
    if mask is not None:
        similarity = similarity * mask[None]
    return 0.8 * l1 + 0.2 * (1.0 - similarity.mean())
