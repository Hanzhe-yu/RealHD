import argparse
import json
import math
import random

import numpy as np
import timm
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from tqdm import tqdm

from features import FEATURES

MODELS = {
    "xception": "legacy_xception",
    "resnet50": "resnet50",
    "efficientformerv2_s0": "efficientformerv2_s0",
}


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite number.")
    return number


def argument_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--features", required=True, choices=FEATURES)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--device", type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser


def configure(parser):
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.seed < 0:
        parser.error("Batch size must be positive. Workers and seed must be nonnegative.")
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return args


def build_model(name, device, weights=None):
    model = timm.create_model(MODELS[name], pretrained=False, num_classes=2)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        for key in ("state_dict", "model_state_dict", "model"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
        if all(key.startswith("module.") for key in state):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
    return model.to(device)


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    targets, logits = [], []
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc="Train" if training else "Evaluate"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            if training:
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            targets.append(labels)
            logits.append(outputs.detach())
    labels = torch.cat(targets)
    outputs = torch.cat(logits)
    epoch_loss = criterion(outputs, labels).item()
    outputs = outputs.cpu()
    predictions = outputs.argmax(dim=1).numpy()
    scores = outputs.softmax(dim=1)[:, 1].numpy()
    truth = labels.cpu().numpy()
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, average="binary", zero_division=0
    )
    return {
        "samples": len(truth),
        "loss": epoch_loss,
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "average_precision": float(average_precision_score(truth, scores)),
    }


def report(record, output):
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
