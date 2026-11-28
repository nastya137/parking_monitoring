"""Build a leakage-aware temporal occupancy dataset from PKLot annotations.

The output contains one observed parking-lot state per regular five-minute
slot. It is intended to be the single source for forecasting, daily-profile
clustering, and anomaly detection. Occupancy targets are never interpolated.

Quality and leakage rules:

* aggregate only valid XML parking-space labels;
* retain frames with at least 95% of the camera's canonical capacity;
* assign observations to the nearest five-minute slot (half-up rounding);
* resolve slot collisions deterministically by timestamp distance and quality;
* preserve the existing camera/day chronological split;
* start a new continuity segment at every missing slot or day boundary.

Run from any directory:
    python src/parking_monitoring/data/build_pklot_temporal.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLIT_ORDER = ("train", "validation", "test")
REQUIRED_FRAME_COLUMNS = {
    "frame_id",
    "camera",
    "weather",
    "timestamp",
    "xml_status",
}
REQUIRED_SPACE_COLUMNS = {"frame_id", "space_id", "occupied", "is_valid"}
REQUIRED_SPLIT_COLUMNS = {
    "frame_id",
    "camera",
    "capture_date",
    "split",
    "external_split",
}


def project_path(root: Path, configured: str | Path) -> Path:
    """Resolve a project-config path without depending on the shell cwd."""
    path = Path(configured)
    return path if path.is_absolute() else root / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_parquet_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, path)


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def aggregate_valid_spaces(spaces: pd.DataFrame) -> pd.DataFrame:
    """Aggregate binary spot labels into one occupancy state per frame."""
    require_columns(spaces, REQUIRED_SPACE_COLUMNS, "PKLot space manifest")
    valid = spaces.loc[spaces["is_valid"].eq(True)].copy()
    if valid.empty:
        raise ValueError("PKLot space manifest has no valid annotations")
    if valid[["frame_id", "space_id"]].isna().any().any():
        raise ValueError("Valid spaces must have frame_id and space_id")
    if valid.duplicated(["frame_id", "space_id"]).any():
        raise ValueError("Duplicate valid frame_id/space_id annotations found")
    if not valid["occupied"].isin([0, 1]).all():
        raise ValueError("Valid spaces must have binary occupied labels")

    aggregated = (
        valid.groupby("frame_id", sort=False, observed=True)
        .agg(
            valid_spaces=("occupied", "size"),
            occupied_spaces=("occupied", "sum"),
        )
        .reset_index()
    )
    aggregated["valid_spaces"] = aggregated["valid_spaces"].astype("int32")
    aggregated["occupied_spaces"] = aggregated["occupied_spaces"].astype("int32")
    return aggregated


def infer_capacities(frame_states: pd.DataFrame) -> dict[str, int]:
    """Use the modal valid-space count as the canonical camera capacity."""
    capacities: dict[str, int] = {}
    eligible = frame_states.loc[
        frame_states["xml_status"].eq("ok") & frame_states["valid_spaces"].notna()
    ]
    for camera, part in eligible.groupby("camera", sort=True, observed=True):
        modes = part["valid_spaces"].mode()
        if modes.empty:
            raise ValueError(f"Cannot infer capacity for camera {camera}")
        # Selecting the largest mode makes a tie deterministic and conservative.
        capacity = int(modes.max())
        if capacity <= 0:
            raise ValueError(f"Invalid inferred capacity for camera {camera}: {capacity}")
        if (part["valid_spaces"] > capacity).any():
            maximum = int(part["valid_spaces"].max())
            raise ValueError(
                f"{camera}: valid-space count {maximum} exceeds modal capacity {capacity}"
            )
        capacities[str(camera)] = capacity
    if not capacities:
        raise ValueError("No camera capacities could be inferred")
    return capacities


def nearest_slot_half_up(timestamps: pd.Series, frequency: pd.Timedelta) -> pd.Series:
    """Round datetimes to a regular grid, resolving exact half steps upward."""
    floor = timestamps.dt.floor(frequency)
    offset = timestamps - floor
    add_step = (offset >= frequency / 2).astype("int8")
    return floor + pd.to_timedelta(add_step * frequency.total_seconds(), unit="s")


def resolve_slot_collisions(
    frame_states: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep one deterministic observation per camera/time slot."""
    candidates = frame_states.copy()
    candidates["absolute_slot_offset_seconds"] = candidates[
        "slot_offset_seconds"
    ].abs()
    candidates = candidates.sort_values(
        [
            "camera",
            "timestamp",
            "absolute_slot_offset_seconds",
            "coverage",
            "source_timestamp",
            "frame_id",
        ],
        ascending=[True, True, True, False, True, True],
        kind="stable",
    )
    duplicated = candidates.duplicated(["camera", "timestamp"], keep=False)
    collision_rows = candidates.loc[duplicated].copy()
    kept = candidates.drop_duplicates(["camera", "timestamp"], keep="first")
    dropped = candidates.loc[
        candidates.duplicated(["camera", "timestamp"], keep="first")
    ].copy()

    kept_lookup = kept.set_index(["camera", "timestamp"])["frame_id"]
    examples: list[dict[str, Any]] = []
    for row in dropped.head(10).itertuples(index=False):
        examples.append(
            {
                "camera": str(row.camera),
                "slot": row.timestamp.isoformat(),
                "kept_frame_id": str(kept_lookup.loc[(row.camera, row.timestamp)]),
                "dropped_frame_id": str(row.frame_id),
                "dropped_absolute_offset_seconds": int(
                    row.absolute_slot_offset_seconds
                ),
            }
        )

    report = {
        "groups": int(
            collision_rows.groupby(["camera", "timestamp"], observed=True).ngroups
        ),
        "candidate_rows": int(len(collision_rows)),
        "discarded_rows": int(len(dropped)),
        "selection_rule": (
            "minimum absolute distance to slot; then maximum coverage; then "
            "earliest source timestamp and frame_id"
        ),
        "examples": examples,
    }
    return kept.drop(columns="absolute_slot_offset_seconds"), report


def add_temporal_features(frame: pd.DataFrame, frequency_minutes: int) -> pd.DataFrame:
    """Add raw calendar features and explicit contiguous-run identifiers."""
    result = frame.sort_values(["camera", "timestamp", "frame_id"]).reset_index(
        drop=True
    )
    result["date"] = result["timestamp"].dt.strftime("%Y-%m-%d")
    result["hour"] = result["timestamp"].dt.hour.astype("int8")
    result["minute"] = result["timestamp"].dt.minute.astype("int8")
    result["minute_of_day"] = (
        result["hour"].astype("int16") * 60 + result["minute"].astype("int16")
    ).astype("int16")
    result["weekday"] = result["timestamp"].dt.day_of_week.astype("int8")
    result["is_weekend"] = result["weekday"].isin([5, 6])

    day_phase = 2.0 * math.pi * result["minute_of_day"].astype("float64") / 1440.0
    week_phase = 2.0 * math.pi * result["weekday"].astype("float64") / 7.0
    result["time_sin"] = np.sin(day_phase).astype("float32")
    result["time_cos"] = np.cos(day_phase).astype("float32")
    result["weekday_sin"] = np.sin(week_phase).astype("float32")
    result["weekday_cos"] = np.cos(week_phase).astype("float32")

    group_keys = ["camera", "date"]
    result["gap_before_minutes"] = (
        result.groupby(group_keys, sort=False, observed=True)["timestamp"]
        .diff()
        .dt.total_seconds()
        .div(60.0)
        .astype("float32")
    )
    expected = float(frequency_minutes)
    first_in_day = result.groupby(group_keys, sort=False, observed=True).cumcount().eq(0)
    new_segment = first_in_day | result["gap_before_minutes"].ne(expected)
    result["segment_number"] = (
        new_segment.groupby([result["camera"], result["date"]], sort=False)
        .cumsum()
        .sub(1)
        .astype("int16")
    )
    result["segment_id"] = (
        result["camera"].astype(str)
        + "/"
        + result["date"]
        + "/"
        + result["segment_number"].astype(str).str.zfill(3)
    )
    result["step_in_segment"] = (
        result.groupby("segment_id", sort=False, observed=True).cumcount().astype("int16")
    )
    return result


def validate_dataset(frame: pd.DataFrame, frequency_minutes: int) -> None:
    if frame.empty:
        raise ValueError("Temporal dataset is empty")
    if frame.duplicated(["camera", "timestamp"]).any():
        raise AssertionError("Duplicate camera/timestamp rows remain")
    if frame["frame_id"].duplicated().any():
        raise AssertionError("A source frame was selected for multiple time slots")
    if frame[["timestamp", "source_timestamp", "split", "weather"]].isna().any().any():
        raise AssertionError("Required output fields contain null values")
    if not frame["split"].isin(SPLIT_ORDER).all():
        raise AssertionError("Unknown primary split in temporal dataset")
    if not frame["external_split"].isin(SPLIT_ORDER).all():
        raise AssertionError("Unknown external split in temporal dataset")
    if not frame["occupancy_rate"].between(0.0, 1.0, inclusive="both").all():
        raise AssertionError("occupancy_rate is outside [0, 1]")
    if not frame["coverage"].between(0.0, 1.0, inclusive="both").all():
        raise AssertionError("coverage is outside [0, 1]")
    if (frame["occupied_spaces"] > frame["valid_spaces"]).any():
        raise AssertionError("occupied_spaces exceeds valid_spaces")
    if not (
        frame["timestamp"].dt.second.eq(0)
        & frame["timestamp"].dt.microsecond.eq(0)
        & frame["timestamp"].dt.minute.mod(frequency_minutes).eq(0)
    ).all():
        raise AssertionError("Timestamps are not aligned to the requested grid")

    split_counts = frame.groupby(["camera", "date"], observed=True)["split"].nunique()
    if not split_counts.eq(1).all():
        raise AssertionError("A camera/day belongs to multiple primary splits")
    external_counts = frame.groupby(
        ["camera", "date"], observed=True
    )["external_split"].nunique()
    if not external_counts.eq(1).all():
        raise AssertionError("A camera/day belongs to multiple external splits")

    for camera, camera_part in frame.groupby("camera", observed=True):
        ranges = {
            split: (
                camera_part.loc[camera_part["split"].eq(split), "timestamp"].min(),
                camera_part.loc[camera_part["split"].eq(split), "timestamp"].max(),
            )
            for split in SPLIT_ORDER
        }
        if any(pd.isna(value) for bounds in ranges.values() for value in bounds):
            raise AssertionError(f"{camera}: primary split is incomplete")
        if not (
            ranges["train"][1] < ranges["validation"][0]
            and ranges["validation"][1] < ranges["test"][0]
        ):
            raise AssertionError(f"{camera}: primary split is not chronological")

    segment_deltas = (
        frame.groupby("segment_id", sort=False, observed=True)["timestamp"]
        .diff()
        .dropna()
        .dt.total_seconds()
    )
    expected_seconds = frequency_minutes * 60
    if not segment_deltas.eq(expected_seconds).all():
        raise AssertionError("A continuity segment contains an irregular time step")


def cast_output_types(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in ("capacity", "valid_spaces", "occupied_spaces", "free_spaces"):
        result[column] = result[column].astype("int16")
    result["slot_offset_seconds"] = result["slot_offset_seconds"].astype("int16")
    for column in ("coverage", "occupancy_rate"):
        result[column] = result[column].astype("float32")
    return result


def split_summary(
    frame: pd.DataFrame, history_steps: int, horizon_steps: int
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    total_steps = history_steps + horizon_steps
    for split in SPLIT_ORDER:
        part = frame.loc[frame["split"].eq(split)]
        segment_sizes = part.groupby("segment_id", observed=True).size()
        windows = int((segment_sizes - total_steps + 1).clip(lower=0).sum())
        summary[split] = {
            "rows": int(len(part)),
            "camera_days": int(part[["camera", "date"]].drop_duplicates().shape[0]),
            "segments": int(part["segment_id"].nunique()),
            "eligible_lstm_windows": windows,
            "occupancy_rate_mean": float(part["occupancy_rate"].mean()),
            "occupancy_rate_std": float(part["occupancy_rate"].std()),
            "timestamp_min": part["timestamp"].min().isoformat(),
            "timestamp_max": part["timestamp"].max().isoformat(),
        }
    return summary


def camera_summary(frame: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for camera, part in frame.groupby("camera", sort=True, observed=True):
        result[str(camera)] = {
            "rows": int(len(part)),
            "camera_days": int(part["date"].nunique()),
            "segments": int(part["segment_id"].nunique()),
            "capacity": int(part["capacity"].iloc[0]),
            "coverage_mean": float(part["coverage"].mean()),
            "occupancy_rate_mean": float(part["occupancy_rate"].mean()),
            "weather_rows": {
                str(key): int(value)
                for key, value in part["weather"].value_counts().sort_index().items()
            },
        }
    return result


def build_temporal_dataset(
    root: Path,
    min_coverage: float = 0.95,
    frequency_minutes: int = 5,
    history_steps: int = 12,
    horizon_steps: int = 6,
    output_path: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must be in (0, 1]")
    if frequency_minutes < 1 or 60 % frequency_minutes != 0:
        raise ValueError("frequency_minutes must be a positive divisor of 60")
    if history_steps < 1 or horizon_steps < 1:
        raise ValueError("history_steps and horizon_steps must be positive")

    config_path = root / "configs" / "paths.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifests = config["manifests"]
    frames_path = project_path(root, manifests["pklot_frames"])
    spaces_path = project_path(root, manifests["pklot_spaces"])
    splits_path = project_path(root, manifests["pklot_split"])
    output_path = output_path or project_path(root, manifests["pklot_temporal"])
    report_path = report_path or project_path(root, manifests["pklot_temporal_report"])

    frames = pd.read_parquet(frames_path)
    spaces = pd.read_parquet(spaces_path)
    splits = pd.read_parquet(splits_path)
    require_columns(frames, REQUIRED_FRAME_COLUMNS, "PKLot frame manifest")
    require_columns(spaces, REQUIRED_SPACE_COLUMNS, "PKLot space manifest")
    require_columns(splits, REQUIRED_SPLIT_COLUMNS, "PKLot split manifest")
    if frames["frame_id"].isna().any() or frames["frame_id"].duplicated().any():
        raise ValueError("Frame IDs must be non-null and unique")
    if splits["frame_id"].isna().any() or splits["frame_id"].duplicated().any():
        raise ValueError("Split frame IDs must be non-null and unique")

    frames = frames[list(REQUIRED_FRAME_COLUMNS)].copy()
    frames["timestamp"] = pd.to_datetime(frames["timestamp"], errors="coerce")
    if frames["timestamp"].isna().any():
        raise ValueError("Every PKLot frame needs a valid timestamp")
    states = frames.merge(
        aggregate_valid_spaces(spaces), on="frame_id", how="left", validate="one_to_one"
    )
    states = states.merge(
        splits[list(REQUIRED_SPLIT_COLUMNS)],
        on="frame_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_split_manifest"),
    )
    if states["split"].isna().any():
        raise ValueError("Some PKLot frames are absent from the split manifest")
    if not states["camera"].eq(states["camera_split_manifest"]).all():
        raise ValueError("Camera mismatch between frame and split manifests")
    states = states.drop(columns="camera_split_manifest")

    source_dates = states["timestamp"].dt.strftime("%Y-%m-%d")
    if not source_dates.eq(states["capture_date"]).all():
        mismatch = int((~source_dates.eq(states["capture_date"])).sum())
        raise ValueError(f"Split capture_date mismatches source timestamp in {mismatch} rows")

    capacities = infer_capacities(states)
    states["capacity"] = states["camera"].map(capacities)
    if states["capacity"].isna().any():
        raise ValueError("A frame camera has no inferred capacity")
    states["coverage"] = states["valid_spaces"] / states["capacity"]

    has_labels = states["xml_status"].eq("ok") & states["valid_spaces"].notna()
    below_coverage = has_labels & states["coverage"].lt(min_coverage)
    eligible = states.loc[has_labels & ~below_coverage].copy()
    eligible["source_timestamp"] = eligible.pop("timestamp")
    eligible["free_spaces"] = eligible["valid_spaces"] - eligible["occupied_spaces"]
    eligible["occupancy_rate"] = (
        eligible["occupied_spaces"] / eligible["valid_spaces"]
    )

    frequency = pd.Timedelta(minutes=frequency_minutes)
    eligible["timestamp"] = nearest_slot_half_up(
        eligible["source_timestamp"], frequency
    )
    eligible["slot_offset_seconds"] = (
        eligible["source_timestamp"] - eligible["timestamp"]
    ).dt.total_seconds().astype("int32")
    selected, collision_report = resolve_slot_collisions(eligible)
    selected = add_temporal_features(selected, frequency_minutes)
    selected = cast_output_types(selected)

    output_columns = [
        "frame_id",
        "camera",
        "timestamp",
        "source_timestamp",
        "date",
        "split",
        "external_split",
        "weather",
        "capacity",
        "valid_spaces",
        "occupied_spaces",
        "free_spaces",
        "coverage",
        "occupancy_rate",
        "slot_offset_seconds",
        "hour",
        "minute",
        "minute_of_day",
        "weekday",
        "is_weekend",
        "time_sin",
        "time_cos",
        "weekday_sin",
        "weekday_cos",
        "gap_before_minutes",
        "segment_number",
        "segment_id",
        "step_in_segment",
    ]
    selected = selected[output_columns]
    validate_dataset(selected, frequency_minutes)
    write_parquet_atomic(output_path, selected)

    manifest_days = splits[
        ["camera", "capture_date", "split", "external_split"]
    ].drop_duplicates()
    output_days = selected[["camera", "date"]].drop_duplicates().rename(
        columns={"date": "capture_date"}
    )
    empty_days = (
        manifest_days.merge(
            output_days,
            on=["camera", "capture_date"],
            how="left",
            indicator=True,
            validate="one_to_one",
        )
        .loc[lambda part: part["_merge"].eq("left_only")]
        .drop(columns="_merge")
        .sort_values(["camera", "capture_date"])
    )

    non_contiguous_gaps = selected.loc[
        selected["gap_before_minutes"].notna()
        & selected["gap_before_minutes"].ne(float(frequency_minutes)),
        "gap_before_minutes",
    ]
    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Observed PKLot parking-load time series for forecasting, "
            "daily-profile clustering, and anomaly detection"
        ),
        "configuration": {
            "frequency_minutes": frequency_minutes,
            "minimum_valid_space_coverage": min_coverage,
            "target": "occupied_spaces / valid_spaces",
            "target_interpolation": "none",
            "split_policy": "reuse chronological camera/day pklot_split manifest",
            "lstm_reference_window": {
                "history_steps": history_steps,
                "history_minutes": history_steps * frequency_minutes,
                "horizon_steps": horizon_steps,
                "horizon_minutes": horizon_steps * frequency_minutes,
            },
        },
        "sources": {
            "frames": {
                "path": str(frames_path),
                "sha256": sha256(frames_path),
                "rows": int(len(frames)),
            },
            "spaces": {
                "path": str(spaces_path),
                "sha256": sha256(spaces_path),
                "rows": int(len(spaces)),
            },
            "splits": {
                "path": str(splits_path),
                "sha256": sha256(splits_path),
                "rows": int(len(splits)),
            },
        },
        "quality": {
            "input_frames": int(len(states)),
            "frames_without_usable_xml_labels": int((~has_labels).sum()),
            "frames_below_coverage_threshold": int(below_coverage.sum()),
            "quality_eligible_frames": int(len(eligible)),
            "slot_collisions": collision_report,
            "output_rows": int(len(selected)),
            "camera_days_in_split_manifest": int(len(manifest_days)),
            "camera_days_without_eligible_output": empty_days.to_dict(
                orient="records"
            ),
            "canonical_capacity_by_camera": capacities,
            "non_contiguous_gaps": {
                "count": int(len(non_contiguous_gaps)),
                "minimum_minutes": (
                    float(non_contiguous_gaps.min())
                    if len(non_contiguous_gaps)
                    else None
                ),
                "maximum_minutes": (
                    float(non_contiguous_gaps.max())
                    if len(non_contiguous_gaps)
                    else None
                ),
            },
        },
        "dataset": {
            "columns": output_columns,
            "rows": int(len(selected)),
            "camera_days": int(
                selected[["camera", "date"]].drop_duplicates().shape[0]
            ),
            "segments": int(selected["segment_id"].nunique()),
            "by_split": split_summary(selected, history_steps, horizon_steps),
            "by_camera": camera_summary(selected),
        },
        "validation": {
            "unique_camera_timestamp": True,
            "chronological_primary_splits": True,
            "camera_day_split_isolation": True,
            "regular_steps_within_segments": True,
            "target_range_0_1": True,
            "scaling_or_encoding_applied": False,
        },
        "outputs": {
            "dataset": str(output_path),
            "dataset_sha256": sha256(output_path),
            "report": str(report_path),
        },
    }
    write_json_atomic(report_path, report)
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    cli.add_argument("--min-coverage", type=float, default=0.95)
    cli.add_argument("--frequency-minutes", type=int, default=5)
    cli.add_argument("--history-steps", type=int, default=12)
    cli.add_argument("--horizon-steps", type=int, default=6)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--report", type=Path)
    args = cli.parse_args()
    root = args.project_root.resolve()
    output = args.output
    report_path = args.report
    if output is not None and not output.is_absolute():
        output = root / output
    if report_path is not None and not report_path.is_absolute():
        report_path = root / report_path
    report = build_temporal_dataset(
        root=root,
        min_coverage=args.min_coverage,
        frequency_minutes=args.frequency_minutes,
        history_steps=args.history_steps,
        horizon_steps=args.horizon_steps,
        output_path=output,
        report_path=report_path,
    )
    print(
        json.dumps(
            {
                "output": report["outputs"]["dataset"],
                "rows": report["dataset"]["rows"],
                "camera_days": report["dataset"]["camera_days"],
                "segments": report["dataset"]["segments"],
                "by_split": report["dataset"]["by_split"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
