"""Command line for collection, transfer learning, evaluation, and the phone demo."""

from argparse import ArgumentParser, ArgumentTypeError
from pathlib import Path
import sys


def nonnegative(value):
    parsed = int(value)
    if parsed < 0:
        raise ArgumentTypeError("Use a nonnegative integer.")
    return parsed


def positive_int(value):
    parsed = nonnegative(value)
    if not parsed:
        raise ArgumentTypeError("Use a positive integer.")
    return parsed


def positive_float(value):
    from math import isfinite

    parsed = float(value)
    if not isfinite(parsed) or parsed <= 0:
        raise ArgumentTypeError("Use a positive finite number.")
    return parsed


def add_detector(parser):
    parser.add_argument("--detector", type=Path, default=Path("weights/face_detection_yunet_2023mar.onnx"))


def add_device(parser, default="auto"):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=default)


def add_host(parser, port):
    parser.add_argument("--host", required=True, help="Laptop IPv4 address on the phone's network")
    parser.add_argument("--port", type=nonnegative, default=port)
    add_tls_dir(parser)


def add_tls_dir(parser):
    parser.add_argument("--tls-dir", type=Path, default=Path(".demo-tls"))


def cli():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    assets = commands.add_parser("assets", help="Download and verify the official YuNet detector")
    add_detector(assets)

    organize = commands.add_parser("import-captures", help="Copy labeled phone captures into the training layout")
    organize.add_argument("--source", type=Path, default=Path("raw_data"))
    organize.add_argument("--output", type=Path, default=Path("data/phone"))
    organize.add_argument("--labels", type=Path, required=True, help="Private CSV with file, subject and kind")

    prepare = commands.add_parser("prepare", help="Crop the iPhone data and assign person-disjoint splits")
    prepare.add_argument("--input", type=Path, default=Path("data/phone"))
    prepare.add_argument("--output", type=Path, default=Path("data/prepared"))
    prepare.add_argument("--supplement", type=Path, help="Optional same-layout supplemental training folder")
    prepare.add_argument("--split-file", type=Path, help="JSON with train, validation and test person lists")
    prepare.add_argument("--seed", type=int, default=3210)
    prepare.add_argument("--sample-fps", type=positive_float, default=4.0)
    prepare.add_argument("--max-frames", type=positive_int, default=16)
    add_detector(prepare)

    train = commands.add_parser("train", help="Fine-tune the ImageNet classifier and calibrate on validation people")
    train.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    train.add_argument("--output", type=Path, default=Path("artifacts/run01"))
    train.add_argument("--imagenet", type=Path, help="Local copy of the official ImageNet checkpoint for offline training")
    train.add_argument("--seed", type=int, default=3210)
    train.add_argument("--batch-size", type=positive_int, default=16)
    train.add_argument("--head-epochs", type=positive_int, default=5)
    train.add_argument("--finetune-epochs", type=nonnegative, default=4)
    train.add_argument("--head-lr", type=positive_float, default=0.001)
    train.add_argument("--finetune-lr", type=positive_float, default=0.0001)
    train.add_argument("--fake-accept-cost", type=positive_float, default=2.0)
    add_device(train)

    evaluate = commands.add_parser("evaluate", help="Score only the held-out phone test presentations")
    evaluate.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    evaluate.add_argument("--checkpoint", type=Path, default=Path("artifacts/run01/checkpoint.pt"))
    evaluate.add_argument("--output", type=Path, default=Path("artifacts/run01/test.json"))
    add_device(evaluate)

    public = commands.add_parser("fetch-public", help="Download a small licensed supplemental dataset")
    public.add_argument("--output", type=Path, default=Path("data/supplement"))
    public.add_argument("--per-category", type=positive_int, default=3)
    public.add_argument("--extra-real", type=nonnegative, default=0, help="Add genuine selfies for training only")
    public.add_argument("--extra-video", type=nonnegative, default=0, help="Add genuine phone camera videos for training only")

    rehearse = commands.add_parser("rehearse-public", help="Train a provisional checkpoint on the public supplement")
    rehearse.add_argument("--input", type=Path, default=Path("data/supplement"))
    rehearse.add_argument("--phone", type=Path, help="Optional labeled phone captures for a mixed-data rehearsal")
    rehearse.add_argument("--output", type=Path, default=Path("artifacts/public-rehearsal"))
    rehearse.add_argument("--imagenet", type=Path, help="Local copy of the official ImageNet weights")
    rehearse.add_argument("--seed", type=int, default=3210)
    rehearse.add_argument("--context-crop", action="store_true", help="Include more area around the detected face")
    add_detector(rehearse)
    add_device(rehearse, default="cpu")

    calibration = commands.add_parser("calibrate-rehearsal", help="Check and tune a provisional model using labeled clips on the actual phone")
    calibration.add_argument("--checkpoint", action="append", dest="checkpoints", type=Path, required=True)
    calibration.add_argument("--captures", type=Path, default=Path("data/phone"))
    calibration.add_argument("--check-captures", type=Path, help="Additional independently recorded takes for checking the selected cutoff")
    calibration.add_argument("--subject", required=True)
    calibration.add_argument("--repeat-windows", action="store_true", help="Also check multiple first-decision windows per clip")
    calibration.add_argument("--output", type=Path, default=Path("artifacts/rehearsal-calibrated"))
    add_detector(calibration)
    add_device(calibration, default="cpu")

    report = commands.add_parser("report", help="Generate the submission PDF from the actual train and test results")
    report.add_argument("--training", type=Path, default=Path("artifacts/run01/training.json"))
    report.add_argument("--test", type=Path, default=Path("artifacts/run01/test.json"))
    report.add_argument("--details", type=Path, default=Path("report-details.json"))
    report.add_argument("--output", type=Path, default=Path("artifacts/CSAI-3210_Assignment2.pdf"))

    tls = commands.add_parser("tls", help="Create local HTTPS credentials and the iPhone trust profile")
    tls.add_argument("--host", required=True, help="Laptop IPv4 address on the phone's network")
    tls.add_argument("--openssl", type=Path, help="Path to OpenSSL if Git for Windows is not in its default location")
    add_tls_dir(tls)

    share = commands.add_parser("share-certificate", help="Serve the iPhone trust profile temporarily")
    add_host(share, 8080)

    serve = commands.add_parser("serve", help="Serve the iPhone interface and run model inference")
    add_host(serve, 8443)
    add_device(serve, default="cpu")
    add_detector(serve)
    serve.add_argument("--checkpoint", type=Path, default=Path("artifacts/run01/checkpoint.pt"))
    phone_mode = serve.add_mutually_exclusive_group()
    phone_mode.add_argument("--preflight", action="store_true", help="Check the phone stream and face detection before training")
    phone_mode.add_argument("--collect", type=Path, metavar="FOLDER", help="Save deliberately recorded data clips into this phone collection folder")
    transport = serve.add_mutually_exclusive_group()
    transport.add_argument("--local-http", action="store_true", help="Loopback-only browser tests without TLS")
    transport.add_argument("--setup", action="store_true", help="Issue local TLS and serve the public iPhone trust profile for three minutes")
    serve.add_argument("--openssl", type=Path, help="Path to OpenSSL for --setup if it is not in its default location")

    args = parser.parse_args()
    if args.command == "assets":
        from .vision import fetch_detector
        print(f"YuNet verified at {fetch_detector(args.detector)}")
    elif args.command == "import-captures":
        from .import_media import import_captures
        import_captures(args)
    elif args.command == "prepare":
        from .data import prepare
        prepare(args.input, args.output, args.detector, args.supplement, args.split_file,
                args.seed, args.sample_fps, args.max_frames)
    elif args.command in ("train", "evaluate"):
        from . import training
        (training.train if args.command == "train" else training.evaluate)(args)
    elif args.command == "fetch-public":
        from .public_data import fetch_public
        fetch_public(args)
    elif args.command == "rehearse-public":
        from .training import rehearse_public
        rehearse_public(args)
    elif args.command == "calibrate-rehearsal":
        from .rehearsal import calibrate_camera
        calibrate_camera(args)
    elif args.command == "report":
        from .report import generate
        generate(args)
    elif args.command == "tls":
        from .tls import create_tls
        create_tls(args)
    else:
        from . import server
        if not 0 <= args.port <= 65535:
            parser.error("--port must be between 0 and 65535.")
        (server.serve if args.command == "serve" else server.share_certificate)(args)


if __name__ == "__main__":
    try:
        cli()
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
