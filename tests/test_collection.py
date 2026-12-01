import io
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from PIL import Image

from liveness.collection import RecordingStore, recording_frames


def clip(color):
    photo = io.BytesIO()
    Image.new("RGB", (48, 48), color).save(photo, format="JPEG")
    jpeg = photo.getvalue()
    return b"".join(pack(">II", stamp, len(jpeg)) + jpeg for stamp in range(0, 5000, 250))


class CollectionTest(unittest.TestCase):
    def test_capture_preserves_frame_times_and_retry_is_idempotent(self):
        with TemporaryDirectory() as folder:
            store = RecordingStore(Path(folder))
            identifier = str(uuid4())
            original = clip("gray")
            first = store.save("p01", "video_replay", identifier, original)
            self.assertEqual(first["counts"]["video_replay"], 1)
            self.assertEqual(store.save("p01", "video_replay", identifier, original), first)
            capture = next(Path(folder).rglob("*.zip"))
            samples = list(recording_frames(capture, 4, 4))
            self.assertEqual([seconds for seconds, _ in samples], [0, 0.25, 0.5, 0.75])
            self.assertEqual(samples[0][1].shape, (48, 48, 3))
            with self.assertRaisesRegex(ValueError, "already uses"):
                store.save("p01", "video_replay", identifier, clip("white"))

    def test_malformed_capture_creates_no_files(self):
        with TemporaryDirectory() as folder:
            store = RecordingStore(Path(folder))
            with self.assertRaisesRegex(ValueError, "frame count"):
                store.save("p01", "real", str(uuid4()), b"bad")
            self.assertEqual(list(Path(folder).iterdir()), [])
