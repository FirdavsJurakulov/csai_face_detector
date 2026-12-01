import unittest

from liveness.data import assign_people
from liveness.protocol import FirstAnswer, KINDS, calibrate, metrics


class PhoneProtocolTest(unittest.TestCase):
    def test_group_assignment_keeps_people_disjoint(self):
        people = {f"p{index:02d}": dict.fromkeys(KINDS) for index in range(8)}
        assignments = assign_people(people, 3210)
        self.assertEqual(assignments, assign_people(people, 3210))
        self.assertEqual(set(assignments), set(people))
        self.assertEqual(
            {split: list(assignments.values()).count(split) for split in set(assignments.values())},
            {"train": 4, "validation": 2, "test": 2},
        )

    def test_first_answer_does_not_change_with_later_frames(self):
        attempt = FirstAnswer()
        initial_scores = [0.1, 0.8, 0.9, 0.02, 0.6, 0.55]
        for step, score in enumerate(initial_scores):
            self.assertIsNone(attempt.add(step * 0.2, score))
        self.assertEqual(attempt.add(1.2, 0.7), 0.6)
        self.assertEqual(attempt.add(1.4, 0.01), 0.6)

    def test_calibration_and_missed_presentation(self):
        rows = [
            {"kind": kind, "score_real": 0.85 if kind == "real" else 0.55}
            for kind in KINDS
        ]
        chosen = calibrate(rows, fake_accept_cost=2)
        self.assertGreater(chosen["threshold_real"], 0.55)
        self.assertLessEqual(chosen["threshold_real"], 0.85)
        measured = metrics(rows + [{"kind": "real", "score_real": None}], chosen["threshold_real"])
        self.assertEqual(measured["accuracy_all_presentations"], 0.8)
        self.assertEqual(measured["coverage"], 0.8)
        self.assertEqual(measured["real_rejected_rate_scored"], 0)
        self.assertEqual(measured["fake_accepted_rate_scored"], 0)
