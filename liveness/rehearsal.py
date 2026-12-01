"""Check whether a provisional model separates genuine and fake clips on this phone."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .data import check_source_duplicates, read_collection, read_manifest, write_crops
from .model import get_device, load_checkpoint
from .protocol import DECISION_FRAMES
from .training import score_presentations
from .vision import FaceDetector


def separating_threshold(live, fake, minimum_live=2):
    if len(live) < minimum_live or not fake:
        raise ValueError(f"Calibration needs {minimum_live} scorable live clip(s) and at least one scorable fake clip.")
    ceiling = max(fake)
    floor = min(live)
    margin = floor - ceiling
    if margin <= 0:
        return None, margin
    return (floor + ceiling) / 2, margin


def decision_windows(rows):
    for row in rows:
        crops = row["crops"]
        last_start = max(0, len(crops) - DECISION_FRAMES)
        step = max(1, DECISION_FRAMES // 2)
        for start in range(0, last_start + 1, step):
            yield {**row, "crops": crops[start:]}


def calibrate_camera(args):
    if args.output.exists():
        raise ValueError(f"Calibration output already exists: {args.output}")
    captures = read_collection(args.captures)
    subject = args.subject
    if subject not in captures:
        raise ValueError(f"No camera captures for participant {subject}.")
    minimum_live = 1 if args.check_captures else 2
    kinds = captures[subject]
    if len(kinds.get("real", ())) < minimum_live or not (set(kinds) - {"real"}):
        raise ValueError(f"Save {minimum_live} live clip(s) and at least one fake clip with the same ID.")
    collection = [("phone", {subject: kinds}, {subject: "train"})]
    check = []
    if args.check_captures:
        checked = read_collection(args.check_captures)
        if subject not in checked or "real" not in checked[subject] or not (set(checked[subject]) - {"real"}):
            raise ValueError("The separate check folder needs a live and a fake take for this participant.")
        check = [("phone", {subject: checked[subject]}, {subject: "train"})]
    check_source_duplicates(collection + check)
    device = get_device(args.device)
    comparisons = []
    with TemporaryDirectory(prefix="csai-camera-calibration-") as staged:
        detector = FaceDetector(args.detector)
        frame_limit = 20 if args.repeat_windows else 10
        prepared = {}

        def scoring_rows(name, captures, model):
            context_scale = getattr(model, "context_crop_scale", None)
            key = (name, model.crop_scale, context_scale)
            if key not in prepared:
                root = Path(staged) / f"{name}-{model.crop_scale}-{context_scale}"
                write_crops(detector, captures, {subject: "train"}, root, 3210, 4, frame_limit,
                            crop_scale=model.crop_scale, context_scale=context_scale)
                rows = read_manifest(root / "manifest.json")["presentations"]
                prepared[key] = root, list(decision_windows(rows)) if args.repeat_windows else rows
            return prepared[key]

        for checkpoint in args.checkpoints:
            model, original_threshold, temporary = load_checkpoint(checkpoint, device)
            if not temporary:
                raise ValueError("This command is for provisional rehearsal checkpoints.")
            root, rows = scoring_rows("calibration", collection, model)
            scored = score_presentations(model, rows, root, device)
            live = [row["score_real"] for row in scored if row["kind"] == "real" and row["score_real"] is not None]
            fake = [row["score_real"] for row in scored if row["kind"] != "real" and row["score_real"] is not None]
            threshold, margin = separating_threshold(live, fake, minimum_live)
            values = {
                "checkpoint": str(checkpoint), "threshold_before": original_threshold,
                "proposed_threshold": threshold, "score_margin": margin,
                "live_scores": live, "fake_scores": fake,
                "presentations_without_a_decision": sum(row["score_real"] is None for row in scored),
            }
            if check:
                check_root, check_rows = scoring_rows("check", check, model)
                tested = score_presentations(model, check_rows, check_root, device)
                values["check"] = [{"kind": row["kind"], "score_real": row["score_real"]} for row in tested]
                values["check_passes"] = threshold is not None and all(
                    row["score_real"] is not None
                    and (row["score_real"] >= threshold) == (row["kind"] == "real")
                    for row in tested
                )
            comparisons.append(values)
            print(json.dumps(values), flush=True)
    eligible = [row for row in comparisons if row["proposed_threshold"] is not None and row.get("check_passes", True)]
    if not eligible:
        raise ValueError("No checkpoint separated these clips at the proposed cutoff. The running model was left in place.")
    best = max(eligible, key=lambda row: row["score_margin"])
    threshold = best["proposed_threshold"]
    bundle = torch.load(best["checkpoint"], map_location="cpu", weights_only=True)
    bundle["threshold_real"] = threshold
    bundle["provisional"] = "Camera-calibrated rehearsal"
    bundle["settings"]["camera_calibration"] = {
        "participant": args.subject, "score_margin": best["score_margin"],
        "calibration_decisions": len(best["live_scores"]) + len(best["fake_scores"]),
        "repeated_windows": args.repeat_windows,
    }
    args.output.mkdir(parents=True)
    torch.save(bundle, args.output / "checkpoint.pt")
    (args.output / "calibration.json").write_text(json.dumps({
        "mode": "rehearsal", "calibration_participant": args.subject, "selected": best,
        "repeated_windows": args.repeat_windows,
        "compared": comparisons,
    }, indent=2), encoding="utf-8")
    print(f"Saved camera-calibrated rehearsal with threshold {threshold:.4f}.")
