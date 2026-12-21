"""Small regression checks that run without the CUDA extensions or datasets."""
import unittest

import torch

from seam360gs.density import densify_and_prune
from seam360gs.gaussians import Gaussians
from seam360gs.pose import merge_panorama, refine_points
from seam360gs.training import reconstruction_l1, refinement_active, regularize_pose


class TrainingTests(unittest.TestCase):
    def test_refinement_schedule(self):
        for step in (1, 199, 200, 224, 3000, 3299, 3300, 3324):
            self.assertFalse(refinement_active(step))
        for step in (225, 2999, 3325):
            self.assertTrue(refinement_active(step))

    def test_pose_penalty_and_translation_gate(self):
        a = torch.ones(1, 3, 4, 8)
        b = torch.ones_like(a)
        gap = torch.zeros(2, 3)
        for step, enabled in [(3999, False), (4000, False), (4025, True)]:
            active = refinement_active(step)
            loss = regularize_pose(torch.tensor(0.), gap, a, b, step, active, 0.5)
            self.assertEqual(gap.requires_grad, enabled)
            self.assertEqual(loss.item(), 6. if active else 0.)

    def test_mask_keeps_full_denominator(self):
        x = torch.ones(3, 760, 2, requires_grad=True)
        y = torch.zeros_like(x)
        full, _ = reconstruction_l1(x, y, "ricoh360")
        self.assertEqual(full.item(), 1)
        masked, mask = reconstruction_l1(x, y, "360roam")
        self.assertAlmostEqual(masked.item(), 712 / 760)
        masked.backward()
        torch.testing.assert_close(x.grad, mask / mask.numel())

    def test_dataset_regions(self):
        from metrics import evaluation_region
        image = torch.arange(760).view(1, 760, 1).expand(3, 760, 1520)
        for dataset, height in (("ricoh360", 760), ("360roam", 712)):
            x, y = evaluation_region(image, image, dataset)
            self.assertEqual(x.shape[1], height)
            self.assertEqual(y[0, -1, 0].item(), height - 1)

    def test_ideal_uses_unwarped_positions(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from seam360gs.renderer import render_ideal

        xyz = torch.randn(4, 3)
        model = SimpleNamespace(get_xyz=xyz)
        expected = torch.zeros(3, 4, 8)
        with patch("seam360gs.renderer._render_pair", return_value=(expected, None, None)) as pair:
            image = render_ideal(None, model, None, 3)
        self.assertIs(image, expected)
        self.assertIs(pair.call_args.args[-2], xyz)
        self.assertIs(pair.call_args.args[-1], xyz)

    def test_back_orientation(self):
        front = torch.zeros(3, 2, 8)
        back = torch.arange(48).view(3, 2, 8).float()
        image = merge_panorama(front, back)
        torch.testing.assert_close(image[:, :, :2], back.flip(1)[:, :, 4:6])
        torch.testing.assert_close(image[:, :, 2:6], front[:, :, 2:6])
        torch.testing.assert_close(image[:, :, 6:], back.flip(1)[:, :, 2:4])

    def test_zero_calibration(self):
        points = torch.tensor([[1., 2., 3.], [-1., 0., 3.]])
        field = torch.zeros(1, 3, 4, 8)
        a, b, _ = refine_points(points, torch.zeros(3), torch.eye(3),
                                torch.zeros(2, 3), field, field)
        for projected in (a, b):
            torch.testing.assert_close(projected, points)

    def test_density_updates_adam(self):
        torch.manual_seed(7)
        model = Gaussians(
            torch.zeros(3, 3), torch.zeros(3, 1, 3), torch.zeros(3, 15, 3),
            torch.tensor([[0.], [0.], [-12.]]),
            torch.tensor([[0.001], [0.02], [0.001]]).expand(3, 3).log(),
            torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1),
            torch.zeros(2, 3), torch.zeros(1, 3, 4, 8), torch.zeros(1, 3, 4, 8),
            "ricoh360", 1.,
        )
        model.get_xyz.sum().backward()
        model.optimizer.step()
        model.xyz_gradient_accum[:2] = 1
        model.denom.fill_(1)
        densify_and_prune(model, 0.005, 1., None, torch.zeros(3), torch.zeros(3))
        self.assertEqual(len(model.get_xyz), 4)
        state = model.optimizer.state[model.get_xyz]
        self.assertEqual(state["step"].item(), 1)
        torch.testing.assert_close(state["exp_avg"][0], torch.full((3,), 0.1))
        self.assertEqual(state["exp_avg"][1:].count_nonzero().item(), 0)
        self.assertEqual(model.denom.count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
