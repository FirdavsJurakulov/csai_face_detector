"""Face detection and the shared training and inference crop."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import cv2

YU_NET_NAME = "face_detection_yunet_2023mar.onnx"
YU_NET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/" + YU_NET_NAME
)
YU_NET_HASH = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
DEFAULT_DETECTOR = Path("weights") / YU_NET_NAME
CROP_SIZE = 224
FACE_CROP_SCALE = 1.2
CONTEXT_CROP_SCALE = 1.8
CAPTURE_LONG_EDGE = 960


def fetch_detector(path: Path) -> Path:
    if path.exists() and sha256(path.read_bytes()).hexdigest() == YU_NET_HASH:
        return path
    with urlopen(YU_NET_URL, timeout=30) as response:
        payload = response.read(1_000_000)
    if sha256(payload).hexdigest() != YU_NET_HASH:
        raise ValueError("YuNet checksum did not match the verified OpenCV Zoo model.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


class FaceDetector:
    def __init__(self, model: Path):
        if not model.is_file():
            raise ValueError(f"YuNet is missing at {model}. Run python -m liveness assets.")
        self.detector = cv2.FaceDetectorYN.create(str(model.resolve()), "", (320, 320), 0.75, 0.3)
        self.input_size = None

    def face(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if self.input_size != size:
            self.detector.setInputSize(size)
            self.input_size = size
        image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        _, faces = self.detector.detect(image)
        if faces is None:
            return None
        largest = max(faces, key=lambda face: float(face[2] * face[3]))
        return (
            float(largest[0]) * width / size[0], float(largest[1]) * height / size[1],
            float(largest[2]) * width / size[0], float(largest[3]) * height / size[1],
        )


def resize_capture(frame):
    height, width = frame.shape[:2]
    scale = CAPTURE_LONG_EDGE / max(height, width)
    if scale >= 1:
        return frame
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def face_crop(frame, box, scale=FACE_CROP_SCALE):
    x, y, width, height = box
    if min(width, height) < 24:
        return None
    side = round(max(width, height) * scale)
    left, top = round(x + (width - side) / 2), round(y + (height - side) / 2)
    right, bottom = left + side, top + side
    image_height, image_width = frame.shape[:2]
    crop = frame[max(0, top):min(bottom, image_height), max(0, left):min(right, image_width)]
    if crop.size == 0:
        return None
    crop = cv2.copyMakeBorder(
        crop, max(0, -top), max(0, bottom - image_height),
        max(0, -left), max(0, right - image_width), cv2.BORDER_REPLICATE,
    )
    method = cv2.INTER_AREA if side > CROP_SIZE else cv2.INTER_LINEAR
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=method)
