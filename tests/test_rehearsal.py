import unittest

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
