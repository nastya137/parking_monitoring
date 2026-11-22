"""Train a PKLot crop occupancy CNN without touching the test split.

Defaults to the same 24k/6k balanced train/validation subset used by the
classical models. An optional ResNet18 transfer-learning mode accepts local
ImageNet weights or an explicit --download-weights flag. Checkpoints contain
model, optimizer, scheduler, training history and dataset fingerprint.

Quick GPU check:
  python src/parking_monitoring/models/train_pklot_cnn.py --epochs 1 \
    --max-train-batches 100 --max-val-batches 30 \
    --output-dir models/pklot/cnn/smoke --artifact-dir artifacts/models/pklot/cnn/smoke
Full run:
  python src/parking_monitoring/models/train_pklot_cnn.py
Resume:
  python src/parking_monitoring/models/train_pklot_cnn.py --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
import yaml


ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("train", "validation", "test")


def project_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SquareResize:
    """Preserve aspect ratio; pad rather than crop away part of a car."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = ImageOps.contain(image, (self.size, self.size), Image.Resampling.BILINEAR)
        square = Image.new("RGB", (self.size, self.size), (128, 128, 128))
        square.paste(image, ((self.size - image.width) // 2, (self.size - image.height) // 2))
        return square


class CropDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, root: Path, transform):
        self.records = [(root / path, int(label), camera)
                        for path, label, camera in rows[["crop_path", "occupied", "camera"]].itertuples(index=False, name=None)]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        path, label, camera = self.records[index]
        with Image.open(path) as source:
            image = self.transform(source)
        return image, label, camera


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 3
        for channels in (32, 64, 128):
            layers.extend((nn.Conv2d(in_channels, channels, 3, padding=1),
                           nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                           nn.Conv2d(channels, channels, 3, padding=1),
                           nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                           nn.MaxPool2d(2)))
            in_channels = channels
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


def make_model(architecture: str, weights: Path | None, download_weights: bool,
               freeze_backbone: bool, resume: bool) -> tuple[nn.Module, str | None]:
    if architecture == "small_cnn":
        if weights or download_weights or freeze_backbone:
            raise ValueError("Weights/freeze-backbone are only supported for resnet18")
        return SmallCNN(), None
    if resume:
        model = resnet18(weights=None)
        source = "checkpoint"
    elif bool(weights) == bool(download_weights):
        raise ValueError("resnet18 requires exactly one of --weights or --download-weights")
    elif download_weights:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        source = "torchvision ResNet18_Weights.DEFAULT"
    else:
        model = resnet18(weights=None)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        source = str(weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    if freeze_backbone:
        for name, parameter in model.named_parameters():
            if not name.startswith("fc."):
                parameter.requires_grad = False
    return model, source


def load_rows(root: Path, path: Path) -> pd.DataFrame:
    rows = pd.read_parquet(path)
    required = {"frame_id", "space_id", "occupied", "split", "crop_path"}
    if missing := required - set(rows.columns):
        raise ValueError(f"Missing row columns: {sorted(missing)}")
    if "read_ok" in rows:
        rows = rows.loc[rows.read_ok == True]
    if "crop_status" in rows:
        rows = rows.loc[rows.crop_status == "found"]
    rows = rows.copy()
    if "camera" not in rows:
        rows["camera"] = rows.frame_id.str.split("/").str[0]
    if rows[["frame_id", "space_id"]].duplicated().any():
        raise ValueError("Duplicate frame/space ID")
    if rows[["frame_id", "space_id", "occupied", "split", "crop_path", "camera"]].isna().any().any():
        raise ValueError("Null values in required columns")
    if not rows.occupied.isin((0, 1)).all() or not rows.split.isin(SPLITS).all():
        raise ValueError("Unexpected occupancy or split value")
    if rows.groupby("frame_id").split.nunique().gt(1).any():
        raise ValueError("A frame appears in multiple splits")
    if rows.groupby("frame_id").camera.nunique().gt(1).any():
        raise ValueError("A frame has inconsistent camera")
    frames = {split: set(rows.loc[rows.split == split, "frame_id"]) for split in SPLITS}
    if frames["train"] & frames["validation"] or frames["train"] & frames["test"] or frames["validation"] & frames["test"]:
        raise ValueError("Frame leakage across splits")
    if not set(rows.camera).issubset({"PUCPR", "UFPR04", "UFPR05"}):
        raise ValueError("Unknown camera")
    for split in ("train", "validation"):
        if rows.loc[rows.split == split].empty:
            raise ValueError(f"Empty {split} data")
    missing_files = [str(root / path) for path in rows.loc[rows.split.isin(("train", "validation")), "crop_path"]
                     if not (root / path).is_file()]
    if missing_files:
        raise FileNotFoundError(f"{len(missing_files)} crop files missing, e.g. {missing_files[:3]}")
    return rows


def transforms_for(architecture: str, size: int):
    mean, std = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)) if architecture == "resnet18" else ((0.5,) * 3, (0.5,) * 3)
    common = [SquareResize(size)]
    train_transform = transforms.Compose(common + [
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.08),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    validation_transform = transforms.Compose(common + [transforms.ToTensor(), transforms.Normalize(mean, std)])
    return train_transform, validation_transform


def scores(y: np.ndarray, prediction: np.ndarray) -> dict:
    return {"accuracy": float(accuracy_score(y, prediction)),
            "precision_occupied": float(precision_score(y, prediction, zero_division=0)),
            "recall_occupied": float(recall_score(y, prediction, zero_division=0)),
            "f1_occupied": float(f1_score(y, prediction, zero_division=0)),
            "confusion_matrix_labels_0_1": confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def run_epoch(model, loader, criterion, optimizer, device, amp_scaler, freeze_backbone,
              limit_batches: int) -> dict:
    training = optimizer is not None
    model.train(training)
    if training and freeze_backbone:
        model.eval()  # Keep pretrained BatchNorm statistics fixed.
        model.fc.train()
    losses, labels, predictions, cameras = 0.0, [], [], []
    count = 0
    for batch_number, (images, targets, batch_cameras) in enumerate(loader):
        if limit_batches and batch_number >= limit_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                amp_scaler.scale(loss).backward()
                amp_scaler.step(optimizer)
                amp_scaler.update()
        size = len(targets)
        losses += loss.item() * size
        count += size
        labels.extend(targets.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        cameras.extend(batch_cameras)
    y = np.asarray(labels, dtype=np.int8)
    pred = np.asarray(predictions, dtype=np.int8)
    if count == 0:
        raise ValueError("No batches processed")
    return {"loss": losses / count, "samples": count, **scores(y, pred),
            "camera_scores": {camera: scores(y[np.asarray(cameras) == camera], pred[np.asarray(cameras) == camera])
                              for camera in sorted(set(cameras))}}


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_history(history: list[dict], artifact_dir: Path) -> None:
    pd.DataFrame(history).to_csv(artifact_dir / "history.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [item["epoch"] for item in history]
    for prefix, name, ax in (("loss", "Loss", axes[0]), ("f1_occupied", "F1 occupied", axes[1])):
        ax.plot(epochs, [item[f"train_{prefix}"] for item in history], label="train")
        ax.plot(epochs, [item[f"validation_{prefix}"] for item in history], label="validation")
        ax.set(title=name, xlabel="Epoch")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(artifact_dir / "learning_curves.png", dpi=150)
    plt.close(fig)


def train(args: argparse.Namespace) -> dict:
    root = args.project_root.resolve()
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    rows_path = args.rows or project_path(root, config["data"]["processed"]) / "features" / "pklot" / "handcrafted" / "rows.parquet"
    model_dir = args.output_dir or project_path(root, config["outputs"]["models"]) / "pklot" / "cnn" / args.architecture
    artifact_dir = args.artifact_dir or project_path(root, config["outputs"]["artifacts"]) / "models" / "pklot" / "cnn" / args.architecture
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32 or args.patience < 1:
        raise ValueError("Check epochs, batch size, image size and patience")
    if args.workers < 0 or args.max_train_batches < 0 or args.max_val_batches < 0:
        raise ValueError("Workers and batch limits must be nonnegative")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    rows = load_rows(root, rows_path)
    train_rows = rows.loc[rows.split == "train"].reset_index(drop=True)
    val_rows = rows.loc[rows.split == "validation"].reset_index(drop=True)
    train_transform, val_transform = transforms_for(args.architecture, args.image_size)
    if args.max_val_batches:
        # A short diagnostic run must not evaluate only the first (often all-free) frames.
        per_group = max(1, (args.max_val_batches * args.batch_size) // 6)
        parts = []
        for camera in ("PUCPR", "UFPR04", "UFPR05"):
            for occupied in (0, 1):
                group = val_rows.loc[(val_rows.camera == camera) & (val_rows.occupied == occupied)]
                parts.append(group.sample(n=min(per_group, len(group)), random_state=args.seed))
        validation_eval = pd.concat(parts, ignore_index=True)
    else:
        validation_eval = val_rows
    validation_loader = DataLoader(CropDataset(validation_eval, root, val_transform),
                                   batch_size=args.batch_size, shuffle=False,
                                   num_workers=args.workers, pin_memory=device.type == "cuda",
                                   persistent_workers=args.workers > 0)
    model, weight_source = make_model(args.architecture, args.weights, args.download_weights,
                                      args.freeze_backbone, args.resume)
    model.to(device)
    learning_rate = args.lr if args.lr is not None else (1e-3 if args.architecture == "small_cnn" else 3e-4)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                   lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss()
    amp_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    fingerprint = sha256(rows_path)
    signature = {"dataset_sha256": fingerprint, "architecture": args.architecture,
                 "image_size": args.image_size, "batch_size": args.batch_size,
                 "freeze_backbone": args.freeze_backbone, "seed": args.seed,
                 "max_train_batches": args.max_train_batches, "max_val_batches": args.max_val_batches,
                 "learning_rate": learning_rate}
    last_path = model_dir / "last.pt"
    best_path = model_dir / "best.pt"
    start_epoch, best_f1, stale, history = 1, -1.0, 0, []
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(last_path)
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        if checkpoint["signature"] != signature:
            raise ValueError("Resume configuration or dataset differs from the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
        scheduler.load_state_dict(checkpoint["scheduler"])
        amp_scaler.load_state_dict(checkpoint["amp_scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint["best_f1"]
        stale = checkpoint["stale"]
        history = checkpoint["history"]
        weight_source = checkpoint["weight_source"]
    elif last_path.exists() or best_path.exists():
        raise FileExistsError(f"Checkpoints already exist in {model_dir}; use --resume or another output dir")
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}, model={args.architecture}, train={len(train_rows):,}, validation={len(val_rows):,}, batch={args.batch_size}", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        # Deterministic epoch-level shuffle; does not change split membership.
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_rows))
        epoch_dataset = CropDataset(train_rows.iloc[order], root, train_transform)
        train_loader = DataLoader(epoch_dataset, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.workers, pin_memory=device.type == "cuda",
                                  persistent_workers=args.workers > 0)
        train_result = run_epoch(model, train_loader, criterion, optimizer, device,
                                 amp_scaler, args.freeze_backbone, args.max_train_batches)
        val_result = run_epoch(model, validation_loader, criterion, None, device,
                               amp_scaler, False, 0)
        scheduler.step(val_result["loss"])
        elapsed = time.perf_counter() - started
        peak_gpu_gib = (round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                        if device.type == "cuda" else None)
        item = {"epoch": epoch, "seconds": round(elapsed, 2), "lr": optimizer.param_groups[0]["lr"],
                "peak_gpu_gib": peak_gpu_gib,
                **{f"train_{key}": value for key, value in train_result.items() if key != "camera_scores"},
                **{f"validation_{key}": value for key, value in val_result.items() if key != "camera_scores"}}
        history.append(item)
        improved = val_result["f1_occupied"] > best_f1 + 1e-4
        if improved:
            best_f1, stale = val_result["f1_occupied"], 0
        else:
            stale += 1
        payload = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "amp_scaler": amp_scaler.state_dict(),
                   "best_f1": best_f1, "stale": stale, "history": history,
                   "signature": signature, "weight_source": weight_source,
                   "validation": val_result}
        save_checkpoint(last_path, payload)
        if improved:
            save_checkpoint(best_path, payload)
        save_history(history, artifact_dir)
        print(f"epoch={epoch} train_loss={train_result['loss']:.4f} val_loss={val_result['loss']:.4f} "
              f"val_f1={val_result['f1_occupied']:.4f} val_acc={val_result['accuracy']:.4f} "
              f"seconds={elapsed:.1f} gpu_gib={peak_gpu_gib} best={best_f1:.4f}", flush=True)
        report = {"architecture": args.architecture, "weights": weight_source, "device": str(device),
                  "rows": str(rows_path), "dataset_sha256": fingerprint,
                  "train_rows": len(train_rows), "validation_rows": len(val_rows),
                  "test_used": False, "image_size": args.image_size,
                  "augmentation_train_only": "brightness 0.18, contrast 0.18, saturation 0.08, horizontal flip 0.5",
                  "batch_size": args.batch_size, "max_train_batches": args.max_train_batches,
                  "max_val_batches": args.max_val_batches, "best_f1": best_f1,
                  "latest_epoch_seconds": round(elapsed, 2), "latest_peak_gpu_gib": peak_gpu_gib,
                  "last_epoch": epoch, "best_checkpoint": str(best_path),
                  "last_checkpoint": str(last_path), "latest_validation_by_camera": val_result["camera_scores"],
                  "note": ("Limited-batch smoke metrics do not estimate full validation quality."
                           if args.max_train_batches or args.max_val_batches else
                           "Metrics use the complete 6k balanced validation subset; the natural test is untouched.")}
        (artifact_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if stale >= args.patience:
            print(f"Early stopping after {stale} epochs without F1 improvement", flush=True)
            break
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--rows", type=Path, help="Parquet with paths/labels/splits; defaults to 36k subset")
    parser.add_argument("--architecture", choices=("small_cnn", "resnet18"), default="small_cnn")
    parser.add_argument("--weights", type=Path, help="Torchvision ResNet18 ImageNet state_dict")
    parser.add_argument("--download-weights", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--workers", type=int, default=0, help="Use 0 by default on Windows")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=0, help="0 means full epoch")
    parser.add_argument("--max-val-batches", type=int, default=0, help="0 means full validation")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = train(args)
    print(json.dumps({"best_f1": result["best_f1"], "last_epoch": result["last_epoch"],
                      "best_checkpoint": result["best_checkpoint"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
