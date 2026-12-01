"""Train, calibrate on validation people, and evaluate fixed checkpoints."""

from collections import Counter
from hashlib import sha256
import json
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .data import check_source_duplicates, read_collection, read_manifest, write_crops
from .model import (
    ARCHITECTURE, FINETUNED_BLOCKS, PRETRAINED_WEIGHTS, configure_training, get_device,
    load_checkpoint, make_model, probabilities, training_mode, transform,
)
from .vision import CONTEXT_CROP_SCALE, FACE_CROP_SCALE, FaceDetector
from .protocol import DECISION_FRAMES, DECISION_SECONDS, FirstAnswer, KINDS, calibrate, metrics, verdict


class TrainingCrops(Dataset):
    def __init__(self, presentations, root):
        self.data = [
            (root / crop["path"], row["kind"], row["source"], row["id"], len(row["crops"]))
            for row in presentations for crop in row["crops"]
        ]
        self.preprocess = transform(augment=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        path, kind, _, _, _ = self.data[index]
        with Image.open(path) as image:
            return self.preprocess(image.convert("RGB")), int(kind == "real")

    def sample_weights(self, required_source="phone", supplement_mass=0.25):
        counts = Counter((row[1], row[2]) for row in {row[3]: row for row in self.data}.values())
        for kind in KINDS:
            available = counts[kind, required_source] if required_source else sum(
                count for (label, _), count in counts.items() if label == kind
            )
            if not available:
                raise ValueError(f"No detected {kind} crops for the selected dataset.")
        weights = []
        for _, kind, source, _, clip_frames in self.data:
            kind_mass = 0.5 if kind == "real" else 0.5 / (len(KINDS) - 1)
            source_mass = 1.0
            if counts[kind, "phone"] and counts[kind, "supplement"]:
                source_mass = supplement_mass if source == "supplement" else 1 - supplement_mass
            weights.append(kind_mass * source_mass / (counts[kind, source] * clip_frames))
        return weights


def score_presentations(model, rows, root, device):
    preprocess = transform()
    use_context = getattr(model, "context_model", None) is not None
    scored = []
    model.eval()
    with torch.inference_mode():
        for row in rows:
            features, contexts, times = [], [], []
            for crop in row["crops"]:
                seconds = crop["seconds"]
                if times and seconds - times[0] >= DECISION_SECONDS:
                    break
                with Image.open(root / crop["path"]) as image:
                    features.append(preprocess(image.convert("RGB")))
                if use_context:
                    with Image.open(root / crop["context_path"]) as image:
                        contexts.append(preprocess(image.convert("RGB")))
                times.append(seconds)
                if len(features) >= DECISION_FRAMES:
                    break
            answer = FirstAnswer()
            if features:
                context_batch = torch.stack(contexts).to(device) if contexts else None
                values = probabilities(model, torch.stack(features).to(device), context_batch).cpu().tolist()
                for seconds, probability in zip(times, values):
                    answer.add(seconds, probability)
            scored.append({
                "id": row["id"], "subject": row["subject"], "kind": row["kind"],
                "original_file": row["original_file"], "score_real": answer.finish(),
                "frames_scored": len(times),
            })
    return scored


def balanced_log_loss(rows):
    losses = {kind: [] for kind in KINDS}
    for row in rows:
        score = row["score_real"]
        if score is not None:
            confidence = score if row["kind"] == "real" else 1.0 - score
            losses[row["kind"]].append(-log(max(confidence, 1e-7)))
    if missing := [kind for kind, values in losses.items() if not values]:
        raise ValueError(f"Validation needs detected faces for: {', '.join(missing)}")
    by_kind = {kind: sum(values) / len(values) for kind, values in losses.items()}
    return (by_kind["real"] + sum(by_kind[kind] for kind in KINDS[1:]) / 3) / 2


def select_rows(info, split):
    return [row for row in info["presentations"] if row["split"] == split]


def training_batches(data, seed, batch_size, required_source="phone", supplement_mass=0.25):
    sampler = WeightedRandomSampler(
        data.sample_weights(required_source, supplement_mass), len(data), replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    return DataLoader(data, batch_size=batch_size, sampler=sampler, num_workers=0)


def fit_epoch(model, batches, optimizer, criterion, device):
    training_mode(model)
    total_loss = 0.0
    for images, labels in batches:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
    return total_loss / len(batches.dataset)


def rehearse_public(args):
    if args.output.exists():
        raise ValueError(f"Rehearsal output already exists: {args.output}")
    public = read_collection(args.input)
    collections = [("supplement", public, dict.fromkeys(public, "train"))]
    local_people = read_collection(args.phone) if args.phone else {}
    if local_people:
        collections.insert(0, ("phone", local_people, dict.fromkeys(local_people, "train")))
    check_source_duplicates(collections)
    device = get_device(args.device)
    crop_scale = CONTEXT_CROP_SCALE if args.context_crop else FACE_CROP_SCALE
    torch.manual_seed(args.seed)
    with TemporaryDirectory(prefix="csai-public-rehearsal-") as temporary:
        root = Path(temporary) / "prepared"
        detector = FaceDetector(args.detector)
        write_crops(detector, collections, dict.fromkeys(local_people, "train"), root, args.seed, 2, 8,
                    crop_scale=crop_scale)
        manifest = read_manifest(root / "manifest.json")
        dataset = TrainingCrops(select_rows(manifest, "train"), root)
        batches = training_batches(dataset, args.seed, 8, required_source=None, supplement_mass=0.5)
        model = make_model(pretrained=True, imagenet_file=args.imagenet).to(device)
        criterion = nn.CrossEntropyLoss()
        for finetune, epochs, lr in ((False, 3, 0.001), (True, 2, 0.0001)):
            configure_training(model, finetune=finetune)
            optimizer = torch.optim.AdamW(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                lr=lr, weight_decay=1e-4,
            )
            for _ in range(epochs):
                loss = fit_epoch(model, batches, optimizer, criterion, device)
                print(f"Rehearsal training loss: {loss:.4f}", flush=True)
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    args.output.mkdir(parents=True)
    checkpoint = args.output / "checkpoint.pt"
    mode = "Mixed-data rehearsal" if local_people else "Public-data rehearsal"
    torch.save({
        "architecture": ARCHITECTURE, "weights": PRETRAINED_WEIGHTS.name,
        "threshold_real": 0.5, "state_dict": state, "provisional": mode,
        "settings": {"dataset_manifest_sha256": None, "mode": mode, "crop_scale": crop_scale},
    }, checkpoint)
    (args.output / "sources.json").write_text(json.dumps(manifest["summary"], indent=2), encoding="utf-8")
    print(f"Saved {checkpoint}. {mode} with an uncalibrated threshold and no held-out result.")



def train(args):
    if args.output.exists():
        raise ValueError(f"Training output already exists: {args.output}")
    info = read_manifest(args.manifest)
    device = get_device(args.device)
    torch.manual_seed(args.seed)
    root = args.manifest.parent
    data = TrainingCrops(select_rows(info, "train"), root)
    development = select_rows(info, "validation")
    for kind in KINDS:
        if not any(row["kind"] == kind and row["crops"] for row in development):
            raise ValueError(f"No detected validation faces for {kind}.")

    batches = training_batches(data, args.seed, args.batch_size)
    model = make_model(pretrained=True, imagenet_file=args.imagenet).to(device)
    criterion = nn.CrossEntropyLoss()
    stages = (
        ("head", args.head_epochs, args.head_lr),
        ("last_feature_blocks_and_head", args.finetune_epochs, args.finetune_lr),
    )
    history = []
    best_loss = float("inf")
    best_state = None
    best_epoch = None
    best_stage = None
    for stage, epochs, lr in stages:
        if not epochs:
            continue
        if best_state is not None:
            model.load_state_dict(best_state)
        configure_training(model, finetune=stage != "head")
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=lr, weight_decay=1e-4,
        )
        for _ in range(epochs):
            training_loss = fit_epoch(model, batches, optimizer, criterion, device)
            development_scores = score_presentations(model, development, root, device)
            dev_loss = balanced_log_loss(development_scores)
            epoch = len(history) + 1
            entry = {
                "epoch": epoch, "stage": stage, "training_loss": training_loss,
                "balanced_validation_log_loss": dev_loss,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            }
            history.append(entry)
            print(json.dumps(entry), flush=True)
            if dev_loss < best_loss:
                best_loss, best_epoch, best_stage = dev_loss, epoch, stage
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    development_scores = score_presentations(model, development, root, device)
    calibrated = calibrate(development_scores, args.fake_accept_cost)
    settings = {
        "architecture": ARCHITECTURE, "weights": PRETRAINED_WEIGHTS.name, "device": str(device),
        "seed": args.seed, "batch_size": args.batch_size, "head_epochs": args.head_epochs,
        "finetune_epochs": args.finetune_epochs, "head_lr": args.head_lr, "finetune_lr": args.finetune_lr,
        "finetune_feature_blocks": FINETUNED_BLOCKS, "best_epoch": best_epoch, "best_stage": best_stage,
        "fake_accept_cost": args.fake_accept_cost, "optimizer": "AdamW", "weight_decay": 1e-4,
        "dataset_manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
    }
    args.output.mkdir(parents=True)
    checkpoint = args.output / "checkpoint.pt"
    torch.save({
        "architecture": ARCHITECTURE, "weights": PRETRAINED_WEIGHTS.name,
        "threshold_real": calibrated["threshold_real"], "state_dict": best_state, "settings": settings,
    }, checkpoint)
    report = {
        "training_settings": settings, "source_counts": info["summary"],
        "training_history": history, "validation_at_selected_threshold": calibrated,
        "supplemental_sources": info.get("supplemental_sources", []),
    }
    (args.output / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {checkpoint}. Validation threshold: {calibrated['threshold_real']:.6f}")


def evaluate(args):
    info = read_manifest(args.manifest)
    device = get_device(args.device)
    checksum = sha256(args.manifest.read_bytes()).hexdigest()
    model, threshold, _ = load_checkpoint(args.checkpoint, device, manifest_checksum=checksum)
    rows = select_rows(info, "test")
    if not rows or {row["kind"] for row in rows} != set(KINDS):
        raise ValueError("The test split must contain all four phone presentation types.")
    scored = score_presentations(model, rows, args.manifest.parent, device)
    for row in scored:
        score = row["score_real"]
        row["verdict"] = verdict(score, threshold) if score is not None else None
        row["correct"] = row["verdict"] == ("REAL" if row["kind"] == "real" else "FAKE")
    summary = metrics(scored, threshold)
    confidence_errors = [
        row for row in scored if not row["correct"] and row["score_real"] is not None
    ]
    confidence_errors.sort(key=lambda row: -abs(row["score_real"] - threshold))
    results = {
        "split": "test", "dataset_manifest_sha256": checksum,
        "metrics": summary, "source_counts": info["summary"]["test"],
        "examples_to_review": (confidence_errors + [row for row in scored if row["verdict"] is None])[:3],
        "predictions": scored,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
