import unittest

import torch

from liveness.model import probabilities
from liveness.rehearsal import separating_threshold


class RehearsalCalibrationTest(unittest.TestCase):
    def test_can_lower_threshold_when_camera_scores_separate(self):
        threshold, margin = separating_threshold([0.24, 0.35], [0.12, 0.17])
        self.assertAlmostEqual(threshold, 0.205)
        self.assertAlmostEqual(margin, 0.07)

    def test_overlapping_scores_do_not_produce_a_threshold(self):
        result = separating_threshold([0.24, 0.35], [0.29])
        self.assertIsNone(result[0])
        self.assertLess(result[1], 0)

    def test_genuine_only_does_not_produce_a_threshold(self):
        with self.assertRaisesRegex(ValueError, "fake clip"):
            separating_threshold([0.3, 0.4], [])

    def test_two_crop_checkpoint_combines_logits_and_requires_context(self):
        model = torch.nn.Identity()
        face = torch.tensor([[0.0, 2.0]])
        context = torch.tensor([[0.0, 0.0]])
        self.assertAlmostEqual(probabilities(model, face).item(), 0.880797, places=6)
        model.context_model = torch.nn.Identity()
        self.assertAlmostEqual(probabilities(model, face, context).item(), 0.731059, places=6)
        with self.assertRaisesRegex(ValueError, "requires a context crop"):
            probabilities(model, face)
