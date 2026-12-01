"""MobileNetV3-Small transfer learning and shared RGB normalization."""

from hashlib import sha256

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import v2

from .vision import CONTEXT_CROP_SCALE, CROP_SIZE, FACE_CROP_SCALE

ARCHITECTURE = "mobilenet_v3_small"
PRETRAINED_WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
PRETRAINED_SHA256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
FINETUNED_BLOCKS = 3
REAL_INDEX = 1


def make_model(pretrained=False, imagenet_file=None):
    weights = PRETRAINED_WEIGHTS if pretrained and imagenet_file is None else None
    model = mobilenet_v3_small(weights=weights)
    if imagenet_file is not None:
        if sha256(imagenet_file.read_bytes()).hexdigest() != PRETRAINED_SHA256:
            raise ValueError("The supplied file is not the official MobileNetV3-Small ImageNet-1K weights.")
        model.load_state_dict(torch.load(imagenet_file, map_location="cpu", weights_only=True))
    classifier = model.classifier[-1]
    model.classifier[-1] = nn.Linear(classifier.in_features, 2)
    return model


def configure_training(model, finetune):
    model.requires_grad_(False)
    model.classifier[-1].requires_grad_(True)
    if finetune:
        model.features[-FINETUNED_BLOCKS:].requires_grad_(True)


def training_mode(model):
    model.train()
    # Frozen backbone statistics and small fine-tuning batches are incompatible with BN updates.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def transform(augment=False):
    operations = [v2.ToImage(), v2.Resize((CROP_SIZE, CROP_SIZE), antialias=True)]
    if augment:
        operations.extend([
            v2.RandomHorizontalFlip(),
            v2.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        ])
    operations.extend([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return v2.Compose(operations)


def probabilities(model, batch, context_batch=None):
    logits = model(batch)
    context_model = getattr(model, "context_model", None)
    if context_model is not None:
        if context_batch is None:
            raise ValueError("This checkpoint requires a context crop.")
        logits = (logits + context_model(context_batch)) / 2
    return logits.softmax(dim=1)[:, REAL_INDEX]


def get_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Set --device cpu.")
    if requested == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return torch.device(requested)


def load_checkpoint(path, device, manifest_checksum=None):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["architecture"] != ARCHITECTURE or bundle["weights"] != PRETRAINED_WEIGHTS.name:
        raise ValueError("This checkpoint uses a different architecture or pretrained model.")
    if manifest_checksum is not None and bundle["settings"]["dataset_manifest_sha256"] != manifest_checksum:
        raise ValueError("This checkpoint was trained against a different data manifest.")
    model = make_model()
    model.crop_scale = float(bundle["settings"].get("crop_scale", FACE_CROP_SCALE))
    if model.crop_scale not in (FACE_CROP_SCALE, CONTEXT_CROP_SCALE):
        raise ValueError("This checkpoint uses an unsupported face crop scale.")
    model.load_state_dict(bundle["state_dict"])
    if "context_state_dict" in bundle:
        if model.crop_scale != FACE_CROP_SCALE:
            raise ValueError("The primary model for two-crop inference must use the face crop.")
        model.context_model = make_model()
        model.context_model.load_state_dict(bundle["context_state_dict"])
        model.context_crop_scale = CONTEXT_CROP_SCALE
    model.to(device).eval()
    return model, float(bundle["threshold_real"]), bundle.get("provisional", False)
