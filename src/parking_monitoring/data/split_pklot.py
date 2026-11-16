"""Create reproducible, leakage-aware PKLot frame splits.

The primary split is chronological within each camera (70/15/15 by distinct
capture dates). The secondary experiment holds out the entire PUCPR parking
lot: UFPR04 and UFPR05 provide chronological train/validation dates, while
PUCPR is the external test set.

Run from any working directory:
    python src/parking_monitoring/data/split_pklot.py

Each row describes a *frame*. Join `split` or `external_split` to
`pklot_spaces.parquet` by `frame_id`; use only spaces with `is_valid=True`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REQUIRED_FRAME_COLUMNS = {"frame_id", "camera", "date", "timestamp", "xml_status"}
REQUIRED_SPACE_COLUMNS = {"frame_id", "occupied", "is_valid"}


def project_path(root: Path, configured: str) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else root / path


def make_splits(
    frames: pd.DataFrame,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    external_test_camera: str = "PUCPR",
    external_train_fraction: float = 0.80,
) -> pd.DataFrame:
    """Assign all frames of a capture day within a camera to one subset."""
    missing = REQUIRED_FRAME_COLUMNS - set(frames.columns)
    if missing:
        raise ValueError(f"Missing frame columns: {sorted(missing)}")
    if frames.empty or frames["frame_id"].isna().any() or frames["frame_id"].duplicated().any():
        raise ValueError("Frame IDs must be non-null and unique")
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
        raise ValueError("Primary train/validation fractions must leave a test subset")
    if not 0 < external_train_fraction < 1:
        raise ValueError("External train fraction must be between 0 and 1")

    result = frames[["frame_id", "camera", "date", "timestamp", "xml_status"]].copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    if result["timestamp"].isna().any():
        raise ValueError("Every frame needs a valid filename-derived timestamp")
    result["capture_date"] = result["timestamp"].dt.strftime("%Y-%m-%d")
    result["split"] = ""
    result["external_split"] = ""

    cameras = sorted(result["camera"].unique())
    if external_test_camera not in cameras or len(cameras) < 2:
        raise ValueError(f"External test camera {external_test_camera!r} is unavailable")

    for camera in cameras:
        mask = result["camera"] == camera
        dates = sorted(result.loc[mask, "capture_date"].unique())
        n_days = len(dates)
        if n_days < 3:
            raise ValueError(f"{camera}: need at least three capture days")
        n_train = max(1, math.floor(n_days * train_fraction))
        n_val = max(1, math.floor(n_days * val_fraction))
        if n_train + n_val >= n_days:
            raise ValueError(f"{camera}: fractions leave no test day")
        primary = {
            day: ("train" if i < n_train else "validation" if i < n_train + n_val else "test")
            for i, day in enumerate(dates)
        }
        result.loc[mask, "split"] = result.loc[mask, "capture_date"].map(primary)

        if camera == external_test_camera:
            result.loc[mask, "external_split"] = "test"
        else:
            n_external_train = min(n_days - 1, max(1, math.floor(n_days * external_train_fraction)))
            external = {
                day: "train" if i < n_external_train else "validation"
                for i, day in enumerate(dates)
            }
            result.loc[mask, "external_split"] = result.loc[mask, "capture_date"].map(external)

    result = result.rename(columns={"date": "source_folder_date"})
    for column in ("split", "external_split"):
        if (result[column] == "").any():
            raise AssertionError(f"Unassigned frame in {column}")
        groups = result.groupby(["camera", "capture_date"])[column].nunique()
        if (groups != 1).any():
            raise AssertionError(f"Same camera/day appears in multiple {column} subsets")

    for camera, group in result.groupby("camera"):
        for column in ("split", "external_split"):
            sequence = [name for name in ("train", "validation", "test") if (group[column] == name).any()]
            first_dates = [group.loc[group[column] == name, "capture_date"].min() for name in sequence]
            last_dates = [group.loc[group[column] == name, "capture_date"].max() for name in sequence]
            if any(left >= right for left, right in zip(last_dates, first_dates[1:])):
                raise AssertionError(f"{camera}: {column} dates are not chronological")
    if set(result.loc[result.camera == external_test_camera, "external_split"]) != {"test"}:
        raise AssertionError("External holdout camera leaked into training")
    if (result.loc[result.camera != external_test_camera, "external_split"] == "test").any():
        raise AssertionError("External test includes non-holdout camera")
    return result.sort_values(["camera", "timestamp", "frame_id"]).reset_index(drop=True)


def summarize(splits: pd.DataFrame, spaces: pd.DataFrame) -> dict:
    """Count frames, days, and valid spot labels in each experiment/subset."""
    missing = REQUIRED_SPACE_COLUMNS - set(spaces.columns)
    if missing:
        raise ValueError(f"Missing space columns: {sorted(missing)}")
    frame_ids = set(splits["frame_id"])
    if not spaces["frame_id"].isin(frame_ids).all():
        raise ValueError("Some parking spaces refer to unknown frames")
    valid = spaces.loc[spaces["is_valid"] == True, ["frame_id", "occupied"]].copy()
    if not valid["occupied"].isin([0, 1]).all():
        raise ValueError("Valid parking spaces must have binary labels")
    joined = valid.merge(
        splits[["frame_id", "camera", "capture_date", "split", "external_split"]],
        on="frame_id", how="left", validate="many_to_one"
    )
    if joined[["split", "external_split"]].isna().any().any():
        raise AssertionError("Unassigned parking space")

    summary: dict[str, dict] = {}
    for column in ("split", "external_split"):
        experiment: dict[str, dict] = {}
        for subset in ("train", "validation", "test"):
            frame_part = splits.loc[splits[column] == subset]
            spot_part = joined.loc[joined[column] == subset]
            labels = Counter(spot_part["occupied"].astype(int))
            if not frame_part.empty and (labels[0] == 0 or labels[1] == 0):
                raise ValueError(f"{column}/{subset} has only one occupancy class")
            experiment[subset] = {
                "frames": int(len(frame_part)),
                "camera_days": int(frame_part[["camera", "capture_date"]].drop_duplicates().shape[0]),
                "valid_spaces": int(len(spot_part)),
                "free": int(labels[0]),
                "occupied": int(labels[1]),
                "occupied_fraction": round(labels[1] / len(spot_part), 4) if len(spot_part) else None,
                "by_camera": {
                    str(camera): int(count)
                    for camera, count in frame_part.groupby("camera").size().items()
                },
            }
        summary[column] = experiment
    return summary


def build_split(root: Path, output_dir: Path | None = None) -> dict:
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    manifests = config["manifests"]
    frames_path = project_path(root, manifests["pklot_frames"])
    spaces_path = project_path(root, manifests["pklot_spaces"])
    frames = pd.read_parquet(frames_path)
    splits = make_splits(frames)
    spaces = pd.read_parquet(spaces_path, columns=["frame_id", "occupied", "is_valid"])
    summary = summarize(splits, spaces)

    if output_dir is None:
        split_path = project_path(root, manifests["pklot_split"])
        report_path = project_path(root, manifests["pklot_split_report"])
    else:
        split_path = output_dir / "pklot_split.parquet"
        report_path = output_dir / "pklot_split_report.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    output = splits[["frame_id", "camera", "capture_date", "split", "external_split"]]
    output.to_parquet(split_path, index=False, compression="zstd")
    folder_mismatch = splits.loc[
        splits["source_folder_date"] != splits["capture_date"],
        ["frame_id", "source_folder_date", "capture_date"],
    ]
    report = {
        "rules": {
            "primary": "chronological by camera and filename-derived capture date: 70% train, 15% validation, remainder test",
            "external": "PUCPR test; UFPR04/UFPR05 each use earliest 80% days for train, later days for validation",
            "unit": "one frame; all spaces inherit their frame's assignment",
        },
        "source_folder_date_mismatches": int(len(folder_mismatch)),
        "mismatch_examples": folder_mismatch.head(10).to_dict(orient="records"),
        "summary": summary,
        "output": str(split_path),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    cli.add_argument("--output-dir", type=Path, help="Override generated output directory")
    args = cli.parse_args()
    report = build_split(args.project_root.resolve(), args.output_dir)
    print(json.dumps({"folder_date_mismatches": report["source_folder_date_mismatches"],
                      "summary": report["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
