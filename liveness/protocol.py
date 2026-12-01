"""The shared first-answer scoring rule and presentation-level metrics."""

from dataclasses import dataclass, field
from math import nextafter
import re
from statistics import median

SAFE_SUBJECT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}")
KINDS = ("real", "print", "screen_photo", "video_replay")
DECISION_FRAMES = 7
DECISION_SECONDS = 1.8
RESET_SECONDS = 0.75


def verdict(score, threshold):
    return "REAL" if score >= threshold else "FAKE"


@dataclass
class FirstAnswer:
    started_at: float | None = None
    scores: list[float] = field(default_factory=list)
    score: float | None = None

    def add(self, seconds, score):
        if self.score is not None:
            return self.score
        if self.started_at is None:
            self.started_at = seconds
        elif seconds - self.started_at >= DECISION_SECONDS:
            return self.finish()
        self.scores.append(score)
        if len(self.scores) >= DECISION_FRAMES:
            self.finish()
        return self.score

    def expire(self, seconds):
        if self.started_at is not None and seconds - self.started_at >= DECISION_SECONDS:
            self.finish()
        return self.score

    def finish(self):
        if self.score is None and self.scores:
            self.score = float(median(self.scores))
        return self.score


def metrics(rows, threshold):
    counts = {
        kind: dict(total=0, predicted_real=0, predicted_fake=0, no_decision=0)
        for kind in KINDS
    }
    for row in rows:
        result = counts[row["kind"]]
        result["total"] += 1
        score = row["score_real"]
        if score is None:
            result["no_decision"] += 1
        else:
            result["predicted_" + verdict(score, threshold).lower()] += 1

    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    real = counts["real"]
    fake = {key: sum(counts[kind][key] for kind in KINDS[1:]) for key in real}
    real_scored = real["predicted_real"] + real["predicted_fake"]
    fake_scored = fake["predicted_real"] + fake["predicted_fake"]
    return {
        "threshold_real": threshold,
        "confusion_matrix": {
            "actual_real": {"predicted_real": real["predicted_real"], "predicted_fake": real["predicted_fake"]},
            "actual_fake": {"predicted_real": fake["predicted_real"], "predicted_fake": fake["predicted_fake"]},
        },
        "fake_accepted_rate_scored": rate(fake["predicted_real"], fake_scored),
        "real_rejected_rate_scored": rate(real["predicted_fake"], real_scored),
        "accuracy_all_presentations": rate(
            real["predicted_real"] + fake["predicted_fake"], real["total"] + fake["total"],
        ),
        "coverage": rate(real_scored + fake_scored, real["total"] + fake["total"]),
        "by_kind": counts,
    }


def calibrate(rows, fake_accept_cost):
    scores = {row["score_real"] for row in rows if row["score_real"] is not None}
    if not any(row["kind"] == "real" and row["score_real"] is not None for row in rows):
        raise ValueError("Validation needs scorable presentations from live people.")
    for kind in KINDS[1:]:
        if not any(row["kind"] == kind and row["score_real"] is not None for row in rows):
            raise ValueError(f"Validation needs scorable {kind} presentations.")
    # A score equal to the threshold is REAL. Midpoints express each possible partition.
    ordered = sorted(scores)
    candidates = [0.0, 1.0] + [
        (lower + upper) / 2 for lower, upper in zip(ordered, ordered[1:])
    ]
    if ordered[-1] == 1.0:
        candidates.append(nextafter(1.0, 2.0))
    best = None
    for threshold in candidates:
        result = metrics(rows, threshold)
        accepted = result["fake_accepted_rate_scored"]
        rejected = result["real_rejected_rate_scored"]
        rank = (fake_accept_cost * accepted + rejected, accepted, abs(threshold - 0.5))
        if best is None or rank < best[0]:
            best = rank, result
    return best[1]

