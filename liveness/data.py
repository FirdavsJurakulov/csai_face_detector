"""Prepare private phone recordings and preserve participant-disjoint splits."""

import json
import random
from collections import Counter
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from PIL import Image, ImageOps
import numpy as np

from .collection import recording_frames
from .protocol import DECISION_SECONDS, KINDS
from .vision import FACE_CROP_SCALE, FaceDetector, face_crop, resize_capture

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm", ".zip"}
SPLITS = ("train", "validation", "test")
MANIFEST_VERSION = 1


def read_collection(root):
    if not root.is_dir():
        raise ValueError(f"Capture folder does not exist: {root}")
    result = {}
    for subject in sorted(root.iterdir()):
        if not subject.is_dir() or subject.name.startswith("."):
            continue
        by_kind = {}
        for kind in KINDS:
            folder = subject / kind
            if folder.is_dir():
                media = sorted(
                    path for path in folder.iterdir()
                    if not path.name.startswith(".") and path.is_file()
                    and path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
                )
                if media:
                    by_kind[kind] = media
        if by_kind:
            result[subject.name] = by_kind
    if not result:
        raise ValueError(f"No supported media under {root}/<person>/<category>/")
    return result


def assign_people(people, seed, split_file=None):
    if len(people) < 3:
        raise ValueError("Use at least three different people for disjoint train, validation and test splits.")
    if split_file is not None:
        mapping = json.loads(split_file.read_text(encoding="utf-8-sig"))
        if not isinstance(mapping, dict) or set(mapping) != set(SPLITS):
            raise ValueError("Split JSON needs train, validation, and test lists.")
        split_people = {}
        for split in SPLITS:
            members = mapping[split]
            if not isinstance(members, list) or not members:
                raise ValueError(f"{split} needs a nonempty list of people.")
            for subject in members:
                if not isinstance(subject, str) or subject not in people or subject in split_people:
                    raise ValueError(f"Unknown or repeated subject in the requested split: {subject!r}")
                split_people[subject] = split
        if set(split_people) != set(people):
            raise ValueError("The requested split must assign every phone participant exactly once.")
        return split_people

    full_people = sorted(subject for subject, categories in people.items() if len(categories) == len(KINDS))
    if len(full_people) < 3:
        raise ValueError("Automatic splitting needs at least three people with all four categories. Use an explicit split JSON for other valid splits.")
    rng = random.Random(seed)
    rng.shuffle(full_people)
    per_holdout = max(1, len(full_people) // 4)
    validation = set(full_people[:per_holdout])
    test = set(full_people[per_holdout:2 * per_holdout])
    return {
        subject: "validation" if subject in validation else "test" if subject in test else "train"
        for subject in people
    }


def frames(path, sample_fps, max_frames):
    if path.suffix.lower() == ".zip":
        yield from recording_frames(path, sample_fps, max_frames)
        return
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        with Image.open(path) as source:
            rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
        yield 0.0, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return

    capture = cv2.VideoCapture(str(path.resolve()))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not decode {path}. Use H.264 in MOV/MP4 or JPEG.")
    try:
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < 300:
            yield from timestamped_frames(capture, sample_fps, max_frames)
            return
        period = round(fps / sample_fps)
        stride = max(1, period)
        planned = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        dense_count = min(max_frames, max(3, round(sample_fps * (DECISION_SECONDS + 0.25))))
        early_end = max(0, (dense_count - 1) * stride)
        if planned > early_end + stride and max_frames > dense_count:
            late = np.linspace(early_end + stride, planned - 1, max_frames - dense_count, dtype=int)
            indices = sorted(set(range(0, early_end + 1, stride)) | set(late.tolist()))
        else:
            indices = range(0, max_frames * stride, stride)
        previous = -1
        for index in indices:
            if index - previous > int(fps):
                if capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    previous = index - 1
            while previous < index - 1:
                if not capture.grab():
                    return
                previous += 1
            ok, frame = capture.read()
            if not ok:
                return
            previous = index
            yield index / fps, frame
    finally:
        capture.release()


def timestamped_frames(capture, sample_fps, max_frames):
    next_sample = 0
    last_time = -1
    index = 0
    saved = 0
    while saved < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        seconds = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not isfinite(seconds) or seconds <= last_time:
            seconds = max(index / 24, last_time + 1 / 24)
        index += 1
        last_time = seconds
        if seconds >= next_sample:
            yield seconds, frame
            saved += 1
            next_sample = seconds + 1 / sample_fps


def prepare(input_dir, output, detector_path, supplemental, split_file, seed, sample_fps, max_frames):
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new folder for a fresh manifest.")
    phone = read_collection(input_dir)
    assignments = assign_people(phone, seed, split_file)
    collections = [("phone", phone, assignments)]
    if supplemental:
        extra = read_collection(supplemental)
        collections.append(("supplement", extra, dict.fromkeys(extra, "train")))

    check_source_duplicates(collections)

    for split in SPLITS:
        kinds = {
            kind for subject, subject_data in phone.items()
            if assignments[subject] == split for kind in subject_data
        }
        if missing := set(KINDS) - kinds:
            raise ValueError(f"Phone {split} is missing: {', '.join(sorted(missing))}")

    detector = FaceDetector(detector_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".preparing-", dir=output.parent) as temporary:
        staged_output = Path(temporary) / output.name
        summary = write_crops(
            detector, collections, assignments, staged_output, seed, sample_fps, max_frames,
            public_sources(supplemental),
        )
        staged_output.rename(output)
    print(json.dumps(summary, indent=2))


def check_source_duplicates(collections):
    seen = {}
    for _, people, _ in collections:
        for kinds in people.values():
            for paths in kinds.values():
                for path in paths:
                    with path.open("rb") as source:
                        digest = file_digest(source, "sha256").hexdigest()
                    if digest in seen:
                        raise ValueError(f"These source files are identical: {seen[digest]} and {path}")
                    seen[digest] = path


def public_sources(supplemental):
    if supplemental is None:
        return []
    provenance = supplemental / "provenance.json"
    if not provenance.is_file():
        return []
    metadata = json.loads(provenance.read_text(encoding="utf-8-sig"))
    return [
        {key: row[key] for key in ("category", "publisher", "license", "license_url", "url")}
        for row in metadata["media"]
        if row["status"] == "verified" and (supplemental / row["path"]).is_file()
    ]


def write_crops(detector, collections, assignments, staged_output, seed, sample_fps, max_frames,
                sources=(), *, crop_scale=FACE_CROP_SCALE, context_scale=None):

    crops_dir = staged_output / "crops"
    crops_dir.mkdir(parents=True)
    rows = []
    for source, people, splits in collections:
        for subject, by_kind in people.items():
            for kind, paths in by_kind.items():
                for path in paths:
                    clip_id = f"clip_{len(rows) + 1:05d}"
                    row = {
                        "id": clip_id, "subject": subject, "split": splits[subject],
                        "kind": kind, "source": source, "original_file": f"{subject}/{kind}/{path.name}",
                        "sampled_frames": 0, "crops": [],
                    }
                    for seconds, frame in frames(path, sample_fps, max_frames):
                        row["sampled_frames"] += 1
                        frame = resize_capture(frame)
                        box = detector.face(frame)
                        crop = face_crop(frame, box, crop_scale) if box is not None else None
                        if crop is None:
                            continue
                        name = f"{clip_id}_{len(row['crops']) + 1:03d}.png"
                        Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).save(crops_dir / name)
                        sample = {"path": f"crops/{name}", "seconds": seconds}
                        if context_scale is not None:
                            context = face_crop(frame, box, context_scale)
                            context_name = f"context_{name}"
                            Image.fromarray(cv2.cvtColor(context, cv2.COLOR_BGR2RGB)).save(crops_dir / context_name)
                            sample["context_path"] = f"crops/{context_name}"
                        row["crops"].append(sample)
                    if not row["sampled_frames"]:
                        raise ValueError(f"Could not read any frames from {path}.")
                    rows.append(row)
    summary = {}
    for split in SPLITS:
        summary[split] = {}
        for source, _, _ in collections:
            subset = [row for row in rows if row["split"] == split and row["source"] == source]
            if subset:
                summary[split][source] = {
                    ("people" if source == "phone" else "sample_groups"): len({row["subject"] for row in subset}),
                    "presentations_by_type": dict(Counter(row["kind"] for row in subset)),
                    "crops_by_type": {
                        kind: sum(len(row["crops"]) for row in subset if row["kind"] == kind)
                        for kind in KINDS
                    },
                    "presentations_without_crops": sum(not row["crops"] for row in subset),
                }
    manifest = {
        "version": MANIFEST_VERSION, "seed": seed, "phone_people": assignments,
        "sample_fps": sample_fps, "max_frames": max_frames, "summary": summary, "presentations": rows,
        "supplemental_sources": list(sources),
    }
    (staged_output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def read_manifest(path):
    info = json.loads(path.read_text(encoding="utf-8"))
    if info["version"] != MANIFEST_VERSION:
        raise ValueError("Unsupported data manifest version.")
    observed = {}
    for row in info["presentations"]:
        subject, split = row["subject"], row["split"]
        if row["source"] == "phone":
            if info["phone_people"].get(subject) != split or observed.setdefault(subject, split) != split:
                raise ValueError(f"Subject {subject!r} crosses splits.")
        elif row["source"] != "supplement" or split != "train":
            raise ValueError("Supplemental media is supported in training only.")
    return info
