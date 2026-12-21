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

from .config import DENSIFY_GRAD_THRESHOLD


def _after_split(weights, split):
    children = weights[split]
    return torch.cat((weights[~split], children, children))


@torch.no_grad()
def densify_and_prune(model, min_opacity, extent, max_screen_size,
                      camera_center, latitude):
    """Run after accumulating per-point screen gradients over training views."""
    limit = 900_000
    count = model.get_xyz.shape[0]
    if count < limit:
        gradients = model.xyz_gradient_accum / model.denom
        gradients[gradients.isnan()] = 0
        distances = torch.norm(model.get_xyz - camera_center, dim=1)
        distance_weight = (distances / extent).clamp_min(1)
        screen_weight = 1.05 / (0.05 + torch.cos(latitude * torch.pi / 2)).reshape(-1)
        cloned = model.densify_and_clone(
            gradients, DENSIFY_GRAD_THRESHOLD, extent * distance_weight
        )
        distance_weight = torch.cat((distance_weight, distance_weight[cloned]))
        screen_weight = torch.cat((screen_weight, screen_weight[cloned]))
        split = model.densify_and_split(
            gradients, DENSIFY_GRAD_THRESHOLD, extent * distance_weight
        )
    else:
        model.reset_stats()

    prune = (model.get_opacity < min_opacity).reshape(-1)
    if model.get_xyz.shape[0] < limit and max_screen_size:
        world_limit = 0.1 * extent * _after_split(distance_weight, split)
        screen_limit = max_screen_size * _after_split(screen_weight, split)
        prune |= model.get_scaling.max(dim=1).values > world_limit
        prune |= model.max_radii2D > screen_limit
    model.prune_points(prune)
    if model.get_xyz.is_cuda:
        torch.cuda.empty_cache()
