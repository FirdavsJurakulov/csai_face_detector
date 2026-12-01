"""Read and save short sequences captured deliberately in collection mode."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from struct import unpack_from
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import UUID
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from .protocol import KINDS, SAFE_SUBJECT

RECORDING_TYPE = "application/octet-stream"
RECORDING_LIMIT = 25 * 1024 * 1024
FRAME_LIMIT = 900_000
FRAME_COUNT_LIMIT = 32


class RecordingStore:
    def __init__(self, folder):
        self.folder = folder.resolve()
        self.lock = Lock()

    def save(self, subject, kind, identifier, payload):
        if not SAFE_SUBJECT.fullmatch(subject) or kind not in KINDS:
            raise ValueError("Use an anonymous participant ID and a valid presentation label.")
        try:
            capture_id = UUID(identifier)
        except ValueError as exc:
            raise ValueError("Invalid recording ID.") from exc
        if capture_id.version != 4 or str(capture_id) != identifier:
            raise ValueError("Invalid recording ID.")

        destination = self.folder / subject / kind / (capture_id.hex + ".zip")
        digest = sha256(payload).hexdigest()
        with self.lock:
            if destination.exists():
                if recording_manifest(destination)["sha256"] != digest:
                    raise ValueError("A different recording already uses this ID.")
                return self.summary(subject, kind)
            frames = parse_recording(payload)
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged = None
            try:
                with NamedTemporaryFile(
                    dir=destination.parent, prefix=".upload-", suffix=".zip", delete=False,
                ) as file:
                    staged = Path(file.name)
                    with ZipFile(file, "w", compression=ZIP_STORED) as archive:
                        archive.writestr("capture.json", json.dumps({
                            "version": 1, "sha256": digest, "times_ms": [time for time, _ in frames],
                        }))
                        for index, (_, picture) in enumerate(frames):
                            archive.writestr(f"{index:02}.jpg", picture)
                staged.replace(destination)
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)
            return self.summary(subject, kind)

    def summary(self, subject, saved_kind):
        counts = {}
        for kind in KINDS:
            directory = self.folder / subject / kind
            counts[kind] = sum(path.is_file() and not path.name.startswith(".") for path in directory.glob("*.zip"))
        return {"kind": saved_kind, "counts": counts}


def parse_recording(payload):
    from PIL import Image

    frames = []
    offset = 0
    previous_time = -1
    while offset < len(payload):
        if len(frames) >= FRAME_COUNT_LIMIT or len(payload) - offset < 8:
            raise ValueError("Invalid recording frame count.")
        milliseconds, size = unpack_from(">II", payload, offset)
        start = offset + 8
        offset = start + size
        if not previous_time < milliseconds <= 6000 or not 0 < size <= FRAME_LIMIT or offset > len(payload):
            raise ValueError("Invalid recording timestamp or frame size.")
        jpeg = payload[start:offset]
        try:
            with Image.open(BytesIO(jpeg)) as image:
                if image.format != "JPEG" or max(image.size) > 1600:
                    raise ValueError("A recording frame has an invalid image format or dimensions.")
                image.verify()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("A recording frame is not readable.") from exc
        frames.append((milliseconds, jpeg))
        previous_time = milliseconds
    if len(frames) < 6 or frames[-1][0] - frames[0][0] < 3400:
        raise ValueError("The recording was too short. Keep Safari open for the full five seconds.")
    return frames


def read_capture_index(archive):
    if archive.getinfo("capture.json").file_size > 2000:
        raise ValueError("Invalid camera recording index.")
    record = json.loads(archive.read("capture.json"))
    if record.get("version") != 1:
        raise ValueError("Unsupported camera recording version.")
    times = record.get("times_ms", [])
    if not isinstance(times, list) or not 6 <= len(times) <= FRAME_COUNT_LIMIT:
        raise ValueError("Invalid camera recording timestamp count.")
    if not all(type(time) is int for time in times):
        raise ValueError("Invalid camera recording timestamps.")
    if times != sorted(set(times)) or not 0 <= times[0] <= times[-1] <= 6000:
        raise ValueError("Invalid camera recording timestamps.")
    return record


def recording_manifest(path):
    with ZipFile(path) as archive:
        return read_capture_index(archive)


def recording_frames(path, sample_fps, max_frames):
    import cv2
    import numpy as np

    try:
        with ZipFile(path) as archive:
            times = read_capture_index(archive)["times_ms"]
            next_sample = 0
            selected = 0
            for index, stamp in enumerate(times):
                seconds = (stamp - times[0]) / 1000
                if seconds + 0.01 < next_sample:
                    continue
                name = f"{index:02}.jpg"
                if archive.getinfo(name).file_size > FRAME_LIMIT:
                    raise ValueError("Camera recording contains an oversized frame.")
                jpeg = np.frombuffer(archive.read(name), dtype=np.uint8)
                image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Camera recording contains an unreadable frame.")
                yield seconds, image
                selected += 1
                if selected >= max_frames:
                    return
                next_sample = seconds + 1 / sample_fps
    except (BadZipFile, KeyError) as exc:
        raise ValueError(f"Unreadable camera recording archive: {path}") from exc
