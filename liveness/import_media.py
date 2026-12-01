"""Copy user-labeled captures into the private dataset layout."""

import csv
from hashlib import file_digest
import re
from shutil import copy2

from PIL import Image, ImageOps

from .data import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from .protocol import KINDS, SAFE_SUBJECT


def digest(path):
    with path.open("rb") as media:
        return file_digest(media, "sha256").digest()


def import_captures(args):
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Keep the original folder and organized output in separate directories.")
    available = {path.name: path for path in source.iterdir() if path.is_file()}
    number_files = {}
    for name, path in available.items():
        if match := re.match(r"^photo_(\d+)_", name):
            number_files.setdefault(match[1], []).append(path)

    pending = []
    imported_by_digest = {}
    if output.exists():
        for path in output.glob("*/*/*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
                imported_by_digest[digest(path)] = path
    with args.labels.open(newline="", encoding="utf-8-sig") as table:
        reader = csv.DictReader(table)
        if not set(("file", "subject", "kind")).issubset(reader.fieldnames or ()):
            raise ValueError("The CSV must include file, subject and kind columns.")
        used = set()
        for line, values in enumerate(reader, 2):
            filename = values["file"].strip()
            subject = values["subject"].strip()
            kind = values["kind"].strip()
            if kind == "exclude":
                continue
            if not SAFE_SUBJECT.fullmatch(subject) or kind not in KINDS:
                raise ValueError(f"Invalid subject or presentation type on CSV line {line}.")
            media = available.get(filename)
            if media is None and filename.isdecimal() and len(matches := number_files.get(filename, [])) == 1:
                media = matches[0]
            if media is None or media in used:
                raise ValueError(f"File missing or repeated on CSV line {line}.")
            suffix = media.suffix.lower()
            if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
                raise ValueError(f"Unsupported capture type on CSV line {line}.")
            rotation = (values.get("rotation") or "").strip()
            if rotation not in ("", "0", "90", "180", "270"):
                raise ValueError(f"Use 0, 90, 180 or 270 degrees of clockwise rotation on line {line}.")
            angle = int(rotation or 0)
            if angle and suffix not in IMAGE_EXTENSIONS:
                raise ValueError("Manual rotation is supported for photos only.")
            name = media.name if not angle else media.stem + ".png"
            destination = output / subject / kind / name
            if destination.exists():
                if not angle and digest(destination) == digest(media):
                    used.add(media)
                    continue
                if angle:
                    with Image.open(media) as original, Image.open(destination) as already:
                        rotated = ImageOps.exif_transpose(original).convert("RGB").rotate(-angle, expand=True)
                        if already.mode == "RGB" and already.size == rotated.size and already.tobytes() == rotated.tobytes():
                            used.add(media)
                            continue
                raise ValueError(f"An existing labeled copy has different contents: {destination}")
            media_digest = digest(media)
            if media_digest in imported_by_digest:
                raise ValueError(f"An identical file was already labeled: {imported_by_digest[media_digest]}")
            imported_by_digest[media_digest] = destination
            pending.append((media, destination, angle))
            used.add(media)

    for media, destination, angle in pending:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if angle:
            with Image.open(media) as original:
                ImageOps.exif_transpose(original).convert("RGB").rotate(-angle, expand=True).save(destination)
        else:
            copy2(media, destination)
    print(f"Organized {len(pending)} new files. The original captures stayed in {source}.")
