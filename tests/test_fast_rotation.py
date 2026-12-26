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

import unittest

import torch

from seam360gs.pose import rotate_rows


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


class FastRotationTest(unittest.TestCase):
    def test_coordinates_and_gradients_match_paper(self):
        generator = torch.Generator().manual_seed(42)
        def sample():
            return torch.randn(128, 3, dtype=torch.float64, generator=generator, requires_grad=True)

        points, angles, weights = sample(), sample(), sample()
        expected = (points[:, None] @ rotation_matrix(angles)).squeeze(1)
        actual = rotate_rows(points, angles)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual, (points, angles), weights),
                        torch.autograd.grad(expected, (points, angles), weights)):
            torch.testing.assert_close(a, b)
