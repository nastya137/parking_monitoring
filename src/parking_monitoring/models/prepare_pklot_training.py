"""Validate PKLot features and prepare chronological splits for classifiers.

Reads X.npy and rows.parquet from the feature extraction step. Fits
StandardScaler on train only. Test labels are stored for later final evaluation;
the majority-class baseline is reported on validation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import yaml


ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("train", "validation", "test")


def project_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def prepare(root: Path, feature_dir: Path | None, output_dir: Path | None,
            force: bool) -> dict:
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    processed = project_path(root, config["data"]["processed"])
    source = feature_dir or processed / "features" / "pklot" / "handcrafted"
    target = output_dir or source / "prepared"
    matrix_path = source / "X.npy"
    rows_path = source / "rows.parquet"
    X = np.load(matrix_path, mmap_mode="r")
    rows = pd.read_parquet(rows_path)
    required = {"frame_id", "space_id", "occupied", "split", "camera", "read_ok"}
    if X.ndim != 2 or X.shape[0] != len(rows) or X.shape[1] < 1:
        raise ValueError("X.npy shape does not match rows.parquet")
    if missing := required.difference(rows.columns):
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")
    if rows[["frame_id", "space_id"]].duplicated().any():
        raise ValueError("Duplicate frame/space rows")
    if rows["read_ok"].isna().any() or not rows["read_ok"].isin([True, False]).all():
        raise ValueError("read_ok must be a complete boolean column")
    if not rows["split"].isin(SPLITS).all() or not rows["occupied"].isin([0, 1]).all():
        raise ValueError("Unexpected split or occupancy label")
    if rows[["frame_id", "space_id", "camera", "split", "occupied"]].isna().any().any():
        raise ValueError("Missing required metadata values")
    if rows.groupby("frame_id")["split"].nunique().gt(1).any():
        raise ValueError("A frame occurs in more than one split")
    if rows.groupby("frame_id")["camera"].nunique().gt(1).any():
        raise ValueError("A frame has inconsistent camera values")

    # Positional indices preserve alignment with the source metadata.
    keep = rows["read_ok"].to_numpy(dtype=bool)
    groups: dict[str, np.ndarray] = {}
    for split in SPLITS:
        indices = np.flatnonzero(keep & (rows["split"].to_numpy() == split))
        if len(indices) == 0:
            raise ValueError(f"No readable rows for {split}")
        groups[split] = indices
        if not rows.iloc[indices]["occupied"].isin([0, 1]).all():
            raise ValueError(f"Invalid labels in {split}")
        if not np.isfinite(X[indices]).all():
            raise ValueError(f"Non-finite features in readable {split} rows")
    if set(rows.iloc[groups["train"]].frame_id) & set(rows.iloc[groups["validation"]].frame_id):
        raise ValueError("Train/validation frame overlap")
    if set(rows.iloc[groups["train"]].frame_id) & set(rows.iloc[groups["test"]].frame_id):
        raise ValueError("Train/test frame overlap")
    if set(rows.iloc[groups["validation"]].frame_id) & set(rows.iloc[groups["test"]].frame_id):
        raise ValueError("Validation/test frame overlap")

    files = [target / name for name in ("X_train.npy", "X_validation.npy", "X_test.npy",
                                        "y_train.npy", "y_validation.npy", "y_test.npy",
                                        "source_rows_train.npy", "source_rows_validation.npy",
                                        "source_rows_test.npy", "scaler.joblib", "report.json")]
    if not force and any(path.exists() for path in files):
        raise FileExistsError(f"Prepared output already exists in {target}; use --force")
    target.mkdir(parents=True, exist_ok=True)

    train_indices = groups["train"]
    scaler = StandardScaler()
    scaler.fit(X[train_indices])
    for split in SPLITS:
        indices = groups[split]
        scaled = scaler.transform(X[indices]).astype(np.float32)
        np.save(target / f"X_{split}.npy", scaled)
        np.save(target / f"y_{split}.npy", rows.iloc[indices]["occupied"].to_numpy(dtype=np.int8))
        np.save(target / f"source_rows_{split}.npy", indices.astype(np.int64))
    joblib.dump(scaler, target / "scaler.joblib")

    y_train = np.load(target / "y_train.npy")
    y_validation = np.load(target / "y_validation.npy")
    baseline = DummyClassifier(strategy="most_frequent").fit(
        np.zeros((len(y_train), 1)), y_train
    )
    prediction = baseline.predict(np.zeros((len(y_validation), 1)))
    report = {
        "feature_source": str(source), "prepared_dir": str(target),
        "feature_dim": int(X.shape[1]), "source_rows": int(len(rows)),
        "excluded_unreadable": int((~keep).sum()),
        "split_counts": {split: int(len(groups[split])) for split in SPLITS},
        "class_counts": {split: {str(label): int((rows.iloc[groups[split]].occupied == label).sum())
                                 for label in (0, 1)} for split in SPLITS},
        "scaler_fit_split": "train",
        "baseline_validation": {
            "strategy": "most_frequent", "predicted_class": int(baseline.classes_[np.argmax(baseline.class_prior_)]),
            "accuracy": float(accuracy_score(y_validation, prediction)),
            "precision_occupied": float(precision_score(y_validation, prediction, zero_division=0)),
            "recall_occupied": float(recall_score(y_validation, prediction, zero_division=0)),
            "f1_occupied": float(f1_score(y_validation, prediction, zero_division=0)),
            "confusion_matrix_labels_0_1": confusion_matrix(y_validation, prediction, labels=[0, 1]).tolist(),
        },
        "alignment": "source_rows_<split>.npy contains row positions in feature_source/rows.parquet",
        "note": "The source subset is balanced by camera/class; final metrics need the full natural test distribution.",
    }
    (target / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--feature-dir", type=Path, help="Defaults to processed/features/pklot/handcrafted")
    parser.add_argument("--output-dir", type=Path, help="Defaults to <feature-dir>/prepared")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = prepare(args.project_root.resolve(), args.feature_dir, args.output_dir, args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
