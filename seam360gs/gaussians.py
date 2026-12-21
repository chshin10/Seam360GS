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

import numpy as np
import torch
from torch import nn

from .config import POSE_RATES


def build_rotation(r):
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device=r.device)

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R


class Gaussians(nn.Module):
    """Static scene with per-point Adam state and shared camera calibration."""

    def __init__(self, xyz, f_dc, f_rest, opacity, scaling, rotation,
                 gap, front, back, dataset, spatial_scale, *, inference=False):
        super().__init__()
        self.points = nn.ParameterDict({
            "xyz": xyz, "f_dc": f_dc, "f_rest": f_rest,
            "opacity": opacity, "scaling": scaling, "rotation": rotation,
        })
        self.gap = nn.Parameter(gap)
        self.front = nn.Parameter(front)
        self.back = nn.Parameter(back)
        if not inference:
            self._setup_optimizer(dataset, spatial_scale)
            self.reset_stats()

    def _setup_optimizer(self, dataset: str, spatial_scale: float):
        rates = POSE_RATES[dataset]
        self.schedules = {
            "xyz": (0.00016 * spatial_scale, 0.0000016 * spatial_scale),
            "translation_gap": (rates.translation_init * spatial_scale,
                            rates.translation_final * spatial_scale),
            "angular_grids": (rates.rotation_init, rates.rotation_final),
        }
        initial = {"xyz": self.schedules["xyz"][0], "f_dc": 0.0025,
                   "f_rest": 0.0025 / 20, "opacity": 0.05,
                   "scaling": 0.005, "rotation": 0.001}
        groups = [dict(params=[self.points[k]], name=k, lr=v) for k, v in initial.items()]
        groups.append(dict(params=[self.gap], name="translation_gap", lr=rates.translation_init))
        groups.append(dict(params=[self.front, self.back], name="angular_grids", lr=rates.rotation_init))
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)

    def update_learning_rate(self, step):
        """Update Adam schedules and return the angular grid rate."""
        t = np.clip(step / 30000, 0, 1)
        for group in self.optimizer.param_groups:
            if group["name"] in self.schedules:
                start, end = self.schedules[group["name"]]
                group["lr"] = np.exp(np.log(start) * (1 - t) + np.log(end) * t)

        return next(g["lr"] for g in self.optimizer.param_groups if g["name"] == "angular_grids")

    @property
    def get_xyz(self):
        return self.points["xyz"]

    @property
    def get_scaling(self):
        return self.points["scaling"].exp()

    @property
    def get_opacity(self):
        return self.points["opacity"].sigmoid()

    @property
    def get_features(self):
        return torch.cat((self.points["f_dc"], self.points["f_rest"]), dim=1)

    @property
    def get_rotation(self):
        return nn.functional.normalize(self.points["rotation"])

    def reset_stats(self):
        n = len(self.get_xyz)
        self.xyz_gradient_accum = self.get_xyz.new_zeros(n, 1)
        self.denom = self.get_xyz.new_zeros(n, 1)
        self.max_radii2D = self.get_xyz.new_zeros(n)

    @torch.no_grad()
    def add_densification_stats(self, projected, visible):
        if projected.grad is not None:
            self.xyz_gradient_accum[visible] += projected.grad[visible, :2].norm(dim=-1, keepdim=True)
            self.denom[visible] += 1

    def _replace(self, group, data, transform):
        old = group["params"][0]
        new = nn.Parameter(data)
        state = self.optimizer.state.pop(old, None)
        if state:
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = transform(state[key])
            self.optimizer.state[new] = state
        self.points[group["name"]] = new
        group["params"][0] = new

    @torch.no_grad()
    def reset_opacity(self):
        p = self.get_opacity.clamp_max(0.01)
        group = next(g for g in self.optimizer.param_groups if g["name"] == "opacity")
        self._replace(group, torch.log(p / (1 - p)), torch.zeros_like)

    @torch.no_grad()
    def prune_points(self, mask):
        keep = ~mask.reshape(-1)
        for group in self.optimizer.param_groups:
            if group["name"] in self.points:
                self._replace(group, group["params"][0][keep], lambda x: x[keep])
        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.denom = self.denom[keep]
        self.max_radii2D = self.max_radii2D[keep]

    def _append(self, children):
        for group in self.optimizer.param_groups:
            if group["name"] in children:
                extra = children[group["name"]]
                self._replace(group, torch.cat((group["params"][0], extra)),
                              lambda x: torch.cat((x, torch.zeros_like(extra))))
        self.reset_stats()

    @torch.no_grad()
    def densify_and_clone(self, grads, threshold, extent):
        selected = (grads.norm(dim=-1) >= threshold) & (
            self.get_scaling.max(dim=1).values <= 0.01 * extent)
        self._append({k: v[selected] for k, v in self.points.items()})
        return selected

    @torch.no_grad()
    def densify_and_split(self, grads, threshold, extent):
        padded = grads.new_zeros(len(self.get_xyz))
        padded[:len(grads)] = grads.flatten()
        selected = (padded >= threshold) & (
            self.get_scaling.max(dim=1).values > 0.01 * extent)
        children = {k: v[selected].repeat(2, *([1] * (v.ndim - 1)))
                    for k, v in self.points.items()}
        std = self.get_scaling[selected].repeat(2, 1)
        samples = torch.normal(torch.zeros_like(std), std)
        rotation = build_rotation(self.points["rotation"][selected]).repeat(2, 1, 1)
        children["xyz"] = torch.bmm(rotation, samples.unsqueeze(-1)).squeeze(-1) + children["xyz"]
        children["scaling"] = torch.log(std / 1.6)
        self._append(children)
        self.prune_points(torch.cat((selected, selected.new_zeros(len(std)))))
        return selected
