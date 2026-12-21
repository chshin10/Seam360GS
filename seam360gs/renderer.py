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

import math
from typing import NamedTuple

import torch

from .pose import merge_panorama, refine_points


class Hemisphere(NamedTuple):
    image: torch.Tensor
    projected: torch.Tensor
    radii: torch.Tensor


class Panorama(NamedTuple):
    image: torch.Tensor
    latitude: torch.Tensor
    front: Hemisphere
    back: Hemisphere

    @torch.no_grad()
    def accumulate(self, model):
        """Call after backward, before any changes to the point set."""
        for side in (self.front, self.back):
            visible = side.radii > 0
            model.max_radii2D[visible] = torch.maximum(
                model.max_radii2D[visible], side.radii[visible]
            )
            model.add_densification_stats(side.projected, visible)


def render(camera, model, background, sh_degree):
    """Render a static panorama from the two calibrated camera frames."""
    front, back, latitude = refine_points(
        model.get_xyz, camera.camera_center, camera.R_ref,
        model.gap, model.front, model.back,
    )
    image, first, second = _render_pair(camera, model, background, sh_degree, front, back)
    return Panorama(image, latitude.detach().flatten(), first, second)


@torch.no_grad()
def render_ideal(camera, model, background, sh_degree):
    """Render both hemispheres from the same unwarped Gaussian positions."""
    xyz = model.get_xyz
    image, _, _ = _render_pair(camera, model, background, sh_degree, xyz, xyz)
    return image


def _render_pair(camera, model, background, sh_degree, front, back):
    from seam360_rasterization import RasterSettings, rasterize

    shared = dict(shs=model.get_features, opacities=model.get_opacity,
                  scales=model.get_scaling, rotations=model.get_rotation)

    def hemisphere(points, transform):
        settings = RasterSettings(
            image_height=camera.image_height,
            image_width=camera.image_width,
            tanfovx=math.tan(camera.FoVx * 0.5),
            tanfovy=math.tan(camera.FoVy * 0.5),
            bg=background,
            viewmatrix=camera.world_view_transform @ transform,
            projmatrix=camera.full_proj_transform @ transform,
            sh_degree=sh_degree, campos=camera.camera_center,
        )
        projected = torch.zeros_like(model.get_xyz, requires_grad=torch.is_grad_enabled())
        image, radii = rasterize(points=points, projected=projected, settings=settings, **shared)
        return Hemisphere(image, projected, radii)

    identity = torch.eye(4, device=front.device, dtype=front.dtype)
    inverted = identity.clone()
    inverted[:3, :3] *= -1
    first = hemisphere(front, identity)
    second = hemisphere(back, inverted)
    image = merge_panorama(first.image, second.image)
    return image, first, second
