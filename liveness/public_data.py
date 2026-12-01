"""Download a small publisher-licensed supplement for private academic training."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import PurePosixPath
from shutil import copyfileobj
from time import sleep
from urllib.parse import quote
from urllib.request import Request, urlopen

USER_AGENT = "CSAI-3210-academic-liveness-project/1.0"
DISPLAY = {
    "repository": "AxonData/Display_replay_attacks",
    "revision": "f5560f659e185ded62c2f09ff502426b0588406e",
    "directory": "Axon Labs Replay Display sample",
    "publisher": "Axon Labs",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "description": "Voluntary direct-capture selfies and recaptures of displayed still selfies.",
}
PRINT = {
    "repository": "AxonData/print-attack-dataset",
    "revision": "9a3f99429fbc0aefa764313c64e285b94d234acc",
    "directory": "Axon Labs Print sample",
    "publisher": "Axon Labs",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "description": "Recaptured flat printed photos.",
}


REPLAY = {
    "repository": "ud-biometrics/2D-mask-attack-dataset",
    "revision": "304819d88b47b9c79a3793a03ea4669b5a351349",
    "directory": "toloka_video_fakes",
    "publisher": "UniData",
    "license": "CC BY-NC-ND 4.0",
    "license_url": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
    "description": "Original face videos played on displays and recaptured. Use and preprocess privately.",
}

EXTRA_REAL = {
    "repository": "AxonData/face-anti-spoofing-dataset",
    "revision": "89d658fffa10ee93cc3010e53741d435fbadd3f6",
    "directory": "Selfies",
    "publisher": "Axon Labs",
    "prefix": "axon_selfie",
    "license": "CC BY-NC 4.0",
    "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
    "description": "Publisher-labeled genuine selfies for noncommercial training.",
}


DIRECT_VIDEO = (
    {
        "repository": "UniqueData/on-device-face-liveness-detection",
        "revision": "da1963ee10e330566eb1049138dd1e191f9f03d1",
        "directory": "files/real",
        "publisher": "TrainingData via UniqueData",
        "prefix": "mobile_live",
        "license": "CC BY-NC-ND 4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
        "description": "Publisher-labeled recordings of live faces from mobile cameras.",
    },
    {
        "repository": "UniDataPro/face-anti-spoofing",
        "revision": "1ffa1fbcf7aa97c283df39162cbfc569e8d3d92e",
        "directory": "files",
        "publisher": "UniData",
        "prefix": "unidata_camera",
        "license": "CC BY-NC-ND 4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
        "description": "Direct-camera face videos from a genuine-only sample. Use and preprocess privately.",
    },
)


def request(url, **headers):
    return urlopen(Request(url, headers={"User-Agent": USER_AGENT, **headers}), timeout=22)


def listing(source):
    base = f"https://huggingface.co/api/datasets/{source['repository']}/tree/{source['revision']}"
    folder = quote(source["directory"])
    with request(f"{base}/{folder}?recursive=true") as response:
        return [item for item in json.load(response) if item["type"] == "file"]


def download_file(output, entry):
    source, kind, index, remote = entry
    suffix = PurePosixPath(remote["path"]).suffix.lower()
    url = f"https://huggingface.co/datasets/{source['repository']}/resolve/{source['revision']}/{quote(remote['path'])}?download=true"
    prefix = source.get("prefix", "axon" if source["publisher"] == "Axon Labs" else "unidata")
    local = output / f"{prefix}_{kind}_{index:02d}" / kind / ("sample" + suffix)
    part = local.with_suffix(local.suffix + ".part")
    local.parent.mkdir(parents=True, exist_ok=True)
    expected = remote.get("lfs", {}).get("oid")

    def valid(path):
        if not path.exists() or path.stat().st_size != remote["size"]:
            return False
        if not expected:
            return True
        with path.open("rb") as payload:
            return file_digest(payload, "sha256").hexdigest() == expected

    if not valid(local):
        for attempt in range(3):
            try:
                offset = part.stat().st_size if part.exists() else 0
                if offset and offset >= remote["size"]:
                    if valid(part):
                        part.replace(local)
                        break
                    part.unlink()
                    offset = 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with request(url, **headers) as response:
                    resumed = offset > 0 and response.status == 206
                    if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Download returned an unexpected content range.")
                    with part.open("ab" if resumed else "wb") as destination:
                        copyfileobj(response, destination, length=256 * 1024)
                if not valid(part):
                    raise ValueError("Downloaded file did not match the publisher's size or checksum.")
                part.replace(local)
                break
            except (OSError, ValueError) as exc:
                if attempt == 2:
                    return {"category": kind, "url": url, "status": "failed", "error": str(exc)}
                sleep((attempt + 1) * 1.5)
    with local.open("rb") as media:
        digest = file_digest(media, "sha256").hexdigest()
    return {
        "category": kind, "path": local.relative_to(output).as_posix(), "url": url,
        "sha256": digest, "bytes": local.stat().st_size, "publisher": source["publisher"],
        "license": source["license"], "license_url": source["license_url"],
        "description": source["description"], "status": "verified",
    }


def fetch_public(args):
    kinds = getattr(args, "categories", ("real", "screen_photo", "print", "video_replay"))
    sources = {
        "real": (DISPLAY, "/Real/"),
        "screen_photo": (DISPLAY, "/Screen/"),
        "print": (PRINT, None),
        "video_replay": (REPLAY, None),
    }
    listings = {}
    jobs = []
    for kind in kinds:
        source, folder = sources[kind]
        repo = source["repository"]
        if repo not in listings:
            listings[repo] = listing(source)
        items = [item for item in listings[repo] if folder is None or folder in item["path"]]
        for index, item in enumerate(sorted(items, key=lambda x: x["size"])[:args.per_category], 1):
            jobs.append((source, kind, index, item))
    if extra := getattr(args, "extra_real", 0):
        items = [item for item in listing(EXTRA_REAL) if PurePosixPath(item["path"]).suffix.lower() in (".jpg", ".jpeg")]
        for index, item in enumerate(sorted(items, key=lambda x: x["path"])[:extra], 1):
            jobs.append((EXTRA_REAL, "real", index, item))
    if extra_video := getattr(args, "extra_video", 0):
        for index, source in enumerate(DIRECT_VIDEO):
            media = [item for item in listing(source) if item["size"] and PurePosixPath(item["path"]).suffix.lower() in (".mp4", ".mov")]
            limit = extra_video if index == 0 else max(1, extra_video // 3)
            for number, item in enumerate(sorted(media, key=lambda row: (row["size"], row["path"]))[:limit], 1):
                jobs.append((source, "real", number, item))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "provenance.json"
    prior = json.loads(manifest.read_text(encoding="utf-8")).get("media", []) if manifest.exists() else []
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(lambda entry: download_file(args.output, entry), jobs):
            results.append(result)
            print(result["category"], result["status"], result.get("path", result.get("error")), flush=True)
    verified = {row["path"]: row for row in prior if row.get("status") == "verified"}
    verified.update((row["path"], row) for row in results if row["status"] == "verified")
    failures = [row for row in results if row["status"] != "verified"]
    manifest.write_text(json.dumps({
        "use": "Supplemental training only. Sample folders are identifiers, not confirmed person IDs.",
        "media": list(verified.values()) + failures,
    }, indent=2), encoding="utf-8")
    print(f"Verified {sum(row['status'] == 'verified' for row in results)}/{len(results)} files.")
