"""Final, test-only evaluation for the parking monitoring project.

This script evaluates already selected models without fitting, threshold
tuning, or any other use of test labels for model selection. It supports:

* PKLot balanced chronological test (6,000 crops) for controlled comparison;
* PKLot natural chronological test (all readable crops) for final reporting;
* Songdo official test for YOLO vehicle detection;
* a unified machine-readable metrics table and evaluation manifest.

Completed stages are reused by default. Pass --force only when intentionally
invalidating a previous final evaluation.

Examples from the project root:
    python src/parking_monitoring/evaluation/evaluate_final_models.py
    python src/parking_monitoring/evaluation/evaluate_final_models.py --stages pklot-balanced
    python src/parking_monitoring/evaluation/evaluate_final_models.py --stages pklot-natural songdo
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Callable, Iterable

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO, __version__ as ultralytics_version
import yaml


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from parking_monitoring.features.extract_pklot_features import FEATURE_DIM, handcrafted  # noqa: E402
from parking_monitoring.models.train_pklot_cnn import SmallCNN, transforms_for  # noqa: E402


DEFAULT_OUTPUT = Path("artifacts/evaluation/final")
STAGES = ("pklot-balanced", "pklot-natural", "songdo")


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path: Path, value: dict | list) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, path)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=np.int8)
    predictions = np.asarray(predictions, dtype=np.int8)
    if labels.shape != predictions.shape or labels.ndim != 1 or labels.size == 0:
        raise ValueError("Labels and predictions must be non-empty aligned vectors")
    if not np.isin(labels, [0, 1]).all() or not np.isin(predictions, [0, 1]).all():
        raise ValueError("Occupancy metrics require binary labels and predictions")
    return {
        "rows": int(len(labels)),
        "free": int((labels == 0).sum()),
        "occupied": int((labels == 1).sum()),
        "occupied_fraction": float(labels.mean()),
        "predicted_occupied_fraction": float(predictions.mean()),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision_occupied": float(precision_score(labels, predictions, zero_division=0)),
        "recall_occupied": float(recall_score(labels, predictions, zero_division=0)),
        "f1_occupied": float(f1_score(labels, predictions, zero_division=0)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def metrics_by_camera(labels: np.ndarray, predictions: np.ndarray,
                      cameras: np.ndarray, model: str) -> list[dict]:
    records = []
    for camera in sorted(np.unique(cameras)):
        mask = cameras == camera
        records.append({"model": model, "camera": str(camera),
                        **classification_metrics(labels[mask], predictions[mask])})
    return records


def confusion_plot(model_metrics: dict[str, dict], title: str, path: Path) -> None:
    names = list(model_metrics)
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.5), squeeze=False)
    for ax, name in zip(axes[0], names):
        matrix = np.asarray(model_metrics[name]["confusion_matrix_labels_0_1"])
        ConfusionMatrixDisplay(matrix, display_labels=["free", "occupied"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set_title(f"{name}\nF1={model_metrics[name]['f1_occupied']:.4f}")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=160)
    plt.close(fig)
    os.replace(temporary, path)


def torch_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


class EvaluationCropDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, root: Path, transform: Callable):
        self.paths = [root / value for value in rows["crop_path"].tolist()]
        self.labels = rows["occupied"].to_numpy(dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        try:
            with Image.open(self.paths[index]) as image:
                tensor = self.transform(image)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot read test crop: {self.paths[index]}") from error
        return tensor, int(self.labels[index])


def load_cnn(checkpoint_path: Path, training_rows_path: Path,
             device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required = {"model", "signature", "epoch", "best_f1"}
    if missing := required.difference(checkpoint):
        raise ValueError(f"CNN checkpoint misses keys: {sorted(missing)}")
    signature = checkpoint["signature"]
    if signature.get("architecture") != "small_cnn" or signature.get("image_size") != 64:
        raise ValueError("This evaluator expects the selected 64px SmallCNN checkpoint")
    actual_fingerprint = sha256(training_rows_path)
    if signature.get("dataset_sha256") != actual_fingerprint:
        raise ValueError("CNN checkpoint training-data fingerprint does not match rows.parquet")
    model = SmallCNN()
    model.load_state_dict(checkpoint["model"], strict=True)
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("CNN checkpoint contains non-finite parameters")
    model.eval().to(device)
    return model, checkpoint


def predict_cnn(rows: pd.DataFrame, root: Path, checkpoint_path: Path,
                training_rows_path: Path, device: torch.device, batch_size: int,
                workers: int) -> tuple[np.ndarray, np.ndarray, dict]:
    model, checkpoint = load_cnn(checkpoint_path, training_rows_path, device)
    _, transform = transforms_for("small_cnn", int(checkpoint["signature"]["image_size"]))
    loader = DataLoader(
        EvaluationCropDataset(rows, root, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    predictions, probabilities = [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_number, (images, _) in enumerate(loader, 1):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                logits = model(images)
            probability = torch.softmax(logits.float(), dim=1)[:, 1]
            probabilities.append(probability.cpu().numpy())
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            if batch_number % 100 == 0:
                done = min(batch_number * batch_size, len(rows))
                print(f"CNN test inference: {done:,}/{len(rows):,}", flush=True)
    elapsed = time.perf_counter() - started
    return (
        np.concatenate(predictions).astype(np.int8),
        np.concatenate(probabilities).astype(np.float32),
        {"seconds": round(elapsed, 3), "device": str(device),
         "checkpoint_epoch": int(checkpoint["epoch"]),
         "checkpoint_validation_f1": float(checkpoint["best_f1"])},
    )


def validate_test_rows(rows: pd.DataFrame, expected_split: str = "test") -> None:
    required = {"frame_id", "space_id", "camera", "occupied", "split", "crop_path"}
    if missing := required.difference(rows.columns):
        raise ValueError(f"Test metadata misses columns: {sorted(missing)}")
    if rows.empty or not rows["split"].eq(expected_split).all():
        raise ValueError("Expected a non-empty, test-only metadata table")
    if rows[["frame_id", "space_id"]].duplicated().any():
        raise ValueError("Duplicate frame/space keys in test metadata")
    if rows[list(required)].isna().any().any() or not rows["occupied"].isin([0, 1]).all():
        raise ValueError("Invalid or missing test metadata values")


def load_balanced_test(root: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict]:
    feature_dir = root / "data/processed/features/pklot/handcrafted"
    prepared = feature_dir / "prepared"
    report = json.loads((prepared / "report.json").read_text(encoding="utf-8"))
    matrix = np.load(prepared / "X_test.npy", mmap_mode="r")
    labels = np.load(prepared / "y_test.npy")
    source_rows = np.load(prepared / "source_rows_test.npy")
    metadata = pd.read_parquet(feature_dir / "rows.parquet")
    rows = metadata.iloc[source_rows].reset_index(drop=True)
    validate_test_rows(rows)
    if matrix.shape != (len(rows), FEATURE_DIM) or len(labels) != len(rows):
        raise ValueError("Balanced test feature, label, and metadata shapes disagree")
    if not np.array_equal(rows["occupied"].to_numpy(dtype=np.int8), labels.astype(np.int8)):
        raise ValueError("Balanced test labels are not aligned with metadata")
    if not np.isfinite(matrix).all():
        raise ValueError("Balanced test contains non-finite features")
    expected = report["split_counts"]["test"]
    if len(rows) != expected:
        raise ValueError(f"Balanced test row count differs from preparation report: {expected}")
    return matrix, labels.astype(np.int8), rows, report


def evaluate_pklot_balanced(args: argparse.Namespace, root: Path,
                            output: Path, device: torch.device) -> dict:
    report_path = output / "pklot_balanced_test.json"
    if report_path.is_file() and not args.force:
        print(f"Reusing completed stage: {report_path}")
        return json.loads(report_path.read_text(encoding="utf-8"))
    matrix, labels, rows, preparation = load_balanced_test(root)
    cameras = rows["camera"].to_numpy()
    model_path = root / "models/pklot/classical/handcrafted/lightgbm.joblib"
    checkpoint_path = root / "models/pklot/cnn/small_cnn/best.pt"
    training_rows_path = root / "data/processed/features/pklot/handcrafted/rows.parquet"

    lightgbm = joblib.load(model_path)
    started = time.perf_counter()
    lightgbm_prediction = lightgbm.predict(matrix).astype(np.int8)
    lightgbm_probability = lightgbm.predict_proba(matrix)[:, 1].astype(np.float32)
    lightgbm_seconds = time.perf_counter() - started
    cnn_prediction, cnn_probability, cnn_runtime = predict_cnn(
        rows, root, checkpoint_path, training_rows_path, device,
        args.cnn_batch_size, args.workers
    )
    models = {
        "lightgbm": {**classification_metrics(labels, lightgbm_prediction),
                     "seconds": round(lightgbm_seconds, 3)},
        "small_cnn": {**classification_metrics(labels, cnn_prediction), **cnn_runtime},
    }
    per_camera = [
        *metrics_by_camera(labels, lightgbm_prediction, cameras, "lightgbm"),
        *metrics_by_camera(labels, cnn_prediction, cameras, "small_cnn"),
    ]
    predictions = rows[["frame_id", "space_id", "camera", "capture_date",
                        "occupied", "crop_path"]].copy()
    predictions["lightgbm_probability_occupied"] = lightgbm_probability
    predictions["lightgbm_prediction"] = lightgbm_prediction
    predictions["cnn_probability_occupied"] = cnn_probability
    predictions["cnn_prediction"] = cnn_prediction
    predictions_path = output / "pklot_balanced_predictions.parquet"
    write_parquet(predictions_path, predictions)
    write_csv(output / "pklot_balanced_metrics_by_camera.csv", pd.DataFrame(per_camera))
    confusion_plot(models, "PKLot balanced chronological test",
                   output / "pklot_balanced_confusion_matrices.png")
    report = {
        "stage": "pklot-balanced",
        "dataset": "PKLot",
        "split": "chronological balanced test",
        "rows": len(rows),
        "frames": int(rows["frame_id"].nunique()),
        "class_counts": {str(k): int(v) for k, v in rows["occupied"].value_counts().sort_index().items()},
        "models": models,
        "per_camera": per_camera,
        "inputs": {
            "prepared_report": preparation,
            "test_matrix_sha256": sha256(root / "data/processed/features/pklot/handcrafted/prepared/X_test.npy"),
            "test_labels_sha256": sha256(root / "data/processed/features/pklot/handcrafted/prepared/y_test.npy"),
            "lightgbm_sha256": sha256(model_path),
            "cnn_checkpoint_sha256": sha256(checkpoint_path),
        },
        "predictions": str(predictions_path),
        "protocol": "No training, calibration, threshold selection, or hyperparameter tuning on test.",
    }
    write_json(report_path, report)
    return report


def load_natural_test(root: Path, config: dict) -> tuple[pd.DataFrame, Path, int]:
    index_path = resolve(root, config["manifests"]["pklot_crop_index"])
    source = pd.read_parquet(index_path)
    test = source.loc[source["split"] == "test"]
    rows = test.loc[test["crop_status"] == "found"].copy()
    excluded = int(len(test) - len(rows))
    rows["camera"] = rows["frame_id"].str.split("/").str[0]
    rows = rows.sort_values(["frame_id", "space_id"], kind="stable").reset_index(drop=True)
    validate_test_rows(rows)
    if not set(rows["camera"]).issubset({"PUCPR", "UFPR04", "UFPR05"}):
        raise ValueError("Natural test contains an unknown PKLot camera")
    return rows, index_path, excluded


def feature_for_path(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            return handcrafted(image)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Cannot extract test features from {path}") from error


def predict_lightgbm_natural(rows: pd.DataFrame, root: Path, scaler_path: Path,
                             model_path: Path, batch_size: int,
                             workers: int) -> tuple[np.ndarray, np.ndarray, dict]:
    scaler = joblib.load(scaler_path)
    model = joblib.load(model_path)
    predictions = np.empty(len(rows), dtype=np.int8)
    probabilities = np.empty(len(rows), dtype=np.float32)
    started = time.perf_counter()
    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for start in range(0, len(rows), batch_size):
            stop = min(start + batch_size, len(rows))
            paths = [root / value for value in rows.iloc[start:stop]["crop_path"]]
            if executor is None:
                features = [feature_for_path(path) for path in paths]
            else:
                features = list(executor.map(feature_for_path, paths))
            matrix = np.stack(features).astype(np.float32, copy=False)
            if matrix.shape != (stop - start, FEATURE_DIM) or not np.isfinite(matrix).all():
                raise ValueError("Invalid handcrafted feature batch")
            scaled = scaler.transform(matrix).astype(np.float32)
            predictions[start:stop] = model.predict(scaled).astype(np.int8)
            probabilities[start:stop] = model.predict_proba(scaled)[:, 1].astype(np.float32)
            if start == 0 or stop == len(rows) or stop % (batch_size * 10) == 0:
                print(f"LightGBM natural-test features: {stop:,}/{len(rows):,}", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    return predictions, probabilities, {
        "seconds_including_feature_extraction": round(time.perf_counter() - started, 3),
        "feature_workers": workers,
        "batch_size": batch_size,
    }


def evaluate_pklot_natural(args: argparse.Namespace, root: Path, config: dict,
                           output: Path, device: torch.device) -> dict:
    report_path = output / "pklot_natural_test.json"
    if report_path.is_file() and not args.force:
        print(f"Reusing completed stage: {report_path}")
        return json.loads(report_path.read_text(encoding="utf-8"))
    rows, index_path, excluded = load_natural_test(root, config)
    labels = rows["occupied"].to_numpy(dtype=np.int8)
    cameras = rows["camera"].to_numpy()
    scaler_path = root / "data/processed/features/pklot/handcrafted/prepared/scaler.joblib"
    model_path = root / "models/pklot/classical/handcrafted/lightgbm.joblib"
    checkpoint_path = root / "models/pklot/cnn/small_cnn/best.pt"
    training_rows_path = root / "data/processed/features/pklot/handcrafted/rows.parquet"

    lightgbm_prediction, lightgbm_probability, lightgbm_runtime = predict_lightgbm_natural(
        rows, root, scaler_path, model_path, args.classical_batch_size,
        args.feature_workers
    )
    cnn_prediction, cnn_probability, cnn_runtime = predict_cnn(
        rows, root, checkpoint_path, training_rows_path, device,
        args.cnn_batch_size, args.workers
    )
    models = {
        "lightgbm": {**classification_metrics(labels, lightgbm_prediction), **lightgbm_runtime},
        "small_cnn": {**classification_metrics(labels, cnn_prediction), **cnn_runtime},
    }
    per_camera = [
        *metrics_by_camera(labels, lightgbm_prediction, cameras, "lightgbm"),
        *metrics_by_camera(labels, cnn_prediction, cameras, "small_cnn"),
    ]
    predictions = rows[["frame_id", "space_id", "camera", "occupied", "crop_path"]].copy()
    predictions["lightgbm_probability_occupied"] = lightgbm_probability
    predictions["lightgbm_prediction"] = lightgbm_prediction
    predictions["cnn_probability_occupied"] = cnn_probability
    predictions["cnn_prediction"] = cnn_prediction
    predictions_path = output / "pklot_natural_predictions.parquet"
    write_parquet(predictions_path, predictions)
    write_csv(output / "pklot_natural_metrics_by_camera.csv", pd.DataFrame(per_camera))
    confusion_plot(models, "PKLot natural chronological test",
                   output / "pklot_natural_confusion_matrices.png")
    report = {
        "stage": "pklot-natural",
        "dataset": "PKLot",
        "split": "full natural chronological test",
        "rows": len(rows),
        "frames": int(rows["frame_id"].nunique()),
        "excluded_non_found_crops": excluded,
        "class_counts": {str(k): int(v) for k, v in rows["occupied"].value_counts().sort_index().items()},
        "models": models,
        "per_camera": per_camera,
        "inputs": {
            "crop_index_sha256": sha256(index_path),
            "scaler_sha256": sha256(scaler_path),
            "lightgbm_sha256": sha256(model_path),
            "cnn_checkpoint_sha256": sha256(checkpoint_path),
        },
        "predictions": str(predictions_path),
        "protocol": "All readable natural-test crops; no fitting or decision-threshold tuning on test.",
    }
    write_json(report_path, report)
    return report


def evaluate_songdo(args: argparse.Namespace, root: Path, config: dict,
                    output: Path, device: torch.device) -> dict:
    report_path = output / "songdo_test.json"
    if report_path.is_file() and not args.force:
        print(f"Reusing completed stage: {report_path}")
        return json.loads(report_path.read_text(encoding="utf-8"))
    weights_path = root / "artifacts/yolo/songdo_full/weights/best.pt"
    data_path = root / "data/processed/songdo/splits/songdo_yolo.yaml"
    test_images = sorted((root / "data/raw/songdo/test/images").glob("*.jpg"))
    test_labels = sorted((root / "data/raw/songdo/test/labels").glob("*.txt"))
    if len(test_images) != 1084 or len(test_labels) != 1084:
        raise ValueError("Songdo official test must contain 1,084 images and labels")
    if {path.stem for path in test_images} != {path.stem for path in test_labels}:
        raise ValueError("Songdo test image and label stems differ")
    yolo_device = "0" if device.type == "cuda" else "cpu"
    model = YOLO(weights_path)
    started = time.perf_counter()
    result = model.val(
        data=str(data_path),
        split="test",
        imgsz=args.yolo_imgsz,
        batch=args.yolo_batch_size,
        device=yolo_device,
        workers=args.workers,
        plots=True,
        project=str(output),
        name="yolo_songdo_test",
        exist_ok=True,
        verbose=True,
    )
    elapsed = time.perf_counter() - started
    box_metrics = result.box
    mean_precision = float(box_metrics.mp)
    mean_recall = float(box_metrics.mr)
    overall_f1 = 2 * mean_precision * mean_recall / max(mean_precision + mean_recall, 1e-12)
    names = result.names if hasattr(result, "names") else model.names
    per_class = []
    for position, class_id in enumerate(np.asarray(box_metrics.ap_class_index, dtype=int)):
        precision, recall, ap50, ap50_95 = map(float, box_metrics.class_result(position))
        per_class.append({
            "class_id": int(class_id),
            "class_name": str(names[int(class_id)]),
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "map50": ap50,
            "map50_95": ap50_95,
        })
    write_csv(output / "songdo_test_metrics_by_class.csv", pd.DataFrame(per_class))
    report = {
        "stage": "songdo",
        "dataset": "Songdo Vision",
        "split": "official test",
        "images": len(test_images),
        "classes": len(names),
        "metrics": {
            "precision": mean_precision,
            "recall": mean_recall,
            "f1_at_ultralytics_operating_point": overall_f1,
            "map50": float(box_metrics.map50),
            "map50_95": float(box_metrics.map),
            "map75": float(box_metrics.map75),
        },
        "per_class": per_class,
        "runtime": {"seconds": round(elapsed, 3), "device": yolo_device,
                    "speed_ms_per_image": {str(k): float(v) for k, v in result.speed.items()}},
        "inputs": {"weights_sha256": sha256(weights_path),
                   "dataset_yaml_sha256": sha256(data_path)},
        "ultralytics_output": str(result.save_dir),
        "protocol": "Official Songdo test evaluated once with the selected best.pt; no test-time tuning.",
        "note": "Detection is reported with precision/recall/mAP; classification accuracy is not defined because true negatives are unbounded.",
    }
    write_json(report_path, report)
    return report


def summary_rows(reports: dict[str, dict], root: Path) -> list[dict]:
    rows = []
    for stage in ("pklot-balanced", "pklot-natural"):
        if stage not in reports:
            continue
        report = reports[stage]
        for model_name, metrics in report["models"].items():
            rows.append({
                "task": "occupancy_classification",
                "dataset": report["dataset"],
                "split": report["split"],
                "model": model_name,
                "samples": report["rows"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision_occupied"],
                "recall": metrics["recall_occupied"],
                "f1": metrics["f1_occupied"],
                "map50": np.nan,
                "map50_95": np.nan,
                "status": "final_test",
            })
    if "songdo" in reports:
        report = reports["songdo"]
        metrics = report["metrics"]
        rows.append({
            "task": "vehicle_detection",
            "dataset": report["dataset"],
            "split": report["split"],
            "model": "YOLO11n Songdo fine-tune",
            "samples": report["images"],
            "accuracy": np.nan,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1_at_ultralytics_operating_point"],
            "map50": metrics["map50"],
            "map50_95": metrics["map50_95"],
            "status": "final_test",
        })
    geo_report_path = root / "artifacts/inference/geotiff/parking_spots/central_v1/report.json"
    if geo_report_path.is_file():
        report = json.loads(geo_report_path.read_text(encoding="utf-8"))
        metrics = report["evaluation"]
        rows.append({
            "task": "geospatial_occupancy_pipeline",
            "dataset": "parking_spots GeoTIFF",
            "split": "single-scene development reference",
            "model": "YOLO + spatial assignment",
            "samples": report["spaces_total"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision_occupied"],
            "recall": metrics["recall_occupied"],
            "f1": metrics["f1_occupied"],
            "map50": np.nan,
            "map50_95": np.nan,
            "status": "development_demo_not_final_test",
        })
    return rows


def build_unified_report(reports: dict[str, dict], root: Path,
                         output: Path, args: argparse.Namespace) -> None:
    rows = summary_rows(reports, root)
    table = pd.DataFrame(rows)
    write_csv(output / "final_metrics.csv", table)
    write_json(output / "final_metrics.json", rows)
    manifest = {
        "objective": "Frozen-model final evaluation; test is never used for selection or tuning.",
        "completed_stages": sorted(reports),
        "stage_reports": {stage: str(output / ({
            "pklot-balanced": "pklot_balanced_test.json",
            "pklot-natural": "pklot_natural_test.json",
            "songdo": "songdo_test.json",
        }[stage])) for stage in reports},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "ultralytics": ultralytics_version,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "parameters": {
            "seed": args.seed,
            "cnn_batch_size": args.cnn_batch_size,
            "classical_batch_size": args.classical_batch_size,
            "feature_workers": args.feature_workers,
            "dataloader_workers": args.workers,
            "yolo_imgsz": args.yolo_imgsz,
            "yolo_batch_size": args.yolo_batch_size,
        },
        "warning": "Any model change after reading final-test metrics requires a new untouched holdout or an explicit statement that the test became validation.",
    }
    write_json(output / "evaluation_report.json", manifest)


def parse_stages(values: Iterable[str]) -> list[str]:
    values = list(values)
    if "all" in values:
        return list(STAGES)
    return [stage for stage in STAGES if stage in values]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stages", nargs="+", choices=(*STAGES, "all"), default=["all"])
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn-batch-size", type=int, default=256)
    parser.add_argument("--classical-batch-size", type=int, default=2048)
    parser.add_argument("--feature-workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader/Ultralytics workers; 0 is safest on Windows")
    parser.add_argument("--yolo-imgsz", type=int, default=960)
    parser.add_argument("--yolo-batch-size", type=int, default=1)
    parser.add_argument("--force", action="store_true",
                        help="Recompute completed final-test stages (normally avoid this)")
    args = parser.parse_args()
    if min(args.cnn_batch_size, args.classical_batch_size, args.yolo_batch_size) < 1:
        parser.error("Batch sizes must be positive")
    if args.feature_workers < 0 or args.workers < 0 or args.yolo_imgsz < 32:
        parser.error("Check worker counts and YOLO image size")

    root = args.project_root.resolve()
    output = resolve(root, args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((root / "configs/paths.yaml").read_text(encoding="utf-8"))
    device = torch_device(args.device)
    set_deterministic(args.seed)
    stages = parse_stages(args.stages)
    if args.force:
        print("WARNING: --force recomputes final-test metrics. Do not tune models from these results.", flush=True)
    print(f"Final evaluation stages={stages}, device={device}, output={output}", flush=True)

    reports: dict[str, dict] = {}
    if "pklot-balanced" in stages:
        reports["pklot-balanced"] = evaluate_pklot_balanced(args, root, output, device)
    if "pklot-natural" in stages:
        reports["pklot-natural"] = evaluate_pklot_natural(args, root, config, output, device)
    if "songdo" in stages:
        reports["songdo"] = evaluate_songdo(args, root, config, output, device)
    # Include previously completed stages so the unified table stays cumulative.
    for stage, filename in (("pklot-balanced", "pklot_balanced_test.json"),
                            ("pklot-natural", "pklot_natural_test.json"),
                            ("songdo", "songdo_test.json")):
        path = output / filename
        if stage not in reports and path.is_file():
            reports[stage] = json.loads(path.read_text(encoding="utf-8"))
    build_unified_report(reports, root, output, args)
    print((output / "final_metrics.csv").read_text(encoding="utf-8-sig"), flush=True)


if __name__ == "__main__":
    main()
