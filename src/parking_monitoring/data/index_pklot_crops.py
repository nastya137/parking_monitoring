"""Match PKLot XML labels to the provided segmented parking-space crops.

The segmented tree uses PUC for PUCPR and the date in the image filename.
Some original-frame folders have incorrect date names, so never copy the
source folder date into a crop path.

Run from any directory:
    python src/parking_monitoring/data/index_pklot_crops.py
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCHEMA = pa.schema([
    ("frame_id", pa.string()),
    ("space_id", pa.string()),
    ("occupied", pa.int8()),
    ("split", pa.string()),
    ("external_split", pa.string()),
    ("crop_path", pa.string()),
    ("crop_status", pa.string()),
])


def project_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def crop_relative_path(
    segmented_relative: str,
    camera: str,
    weather: str,
    capture_date: str,
    frame_id: str,
    space_id: str,
    occupied: int,
) -> str:
    """Return a project-relative path based on the true capture date."""
    if occupied not in (0, 1):
        raise ValueError(f"Unexpected occupied value: {occupied}")
    if not str(space_id).isdigit():
        raise ValueError(f"Non-numeric space ID: {space_id!r}")
    crop_camera = "PUC" if camera == "PUCPR" else camera
    state = "Occupied" if occupied else "Empty"
    stem = frame_id.rsplit("/", 1)[-1]
    return "/".join((segmented_relative.rstrip("/"), crop_camera, weather,
                     capture_date, state, f"{stem}#{int(space_id):03d}.jpg"))


def _file_names(folder: Path) -> set[str]:
    if not folder.is_dir():
        return set()
    with os.scandir(folder) as entries:
        return {entry.name for entry in entries if entry.is_file()}


def build_index(root: Path, output_dir: Path | None = None) -> dict:
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    manifest = config["manifests"]
    segmented_cfg = config["data"]["pklot"]["segmented"]
    segmented_root = project_path(root, segmented_cfg)
    if not segmented_root.is_dir():
        raise FileNotFoundError(segmented_root)
    segmented_relative = segmented_root.relative_to(root).as_posix()

    frames = pd.read_parquet(project_path(root, manifest["pklot_frames"]),
                             columns=["frame_id", "weather"])
    spaces = pd.read_parquet(project_path(root, manifest["pklot_spaces"]),
                             columns=["frame_id", "space_id", "occupied", "is_valid"])
    splits = pd.read_parquet(project_path(root, manifest["pklot_split"]),
                             columns=["frame_id", "camera", "capture_date", "split", "external_split"])
    valid = spaces.loc[spaces["is_valid"] == True, ["frame_id", "space_id", "occupied"]]
    if not valid["occupied"].isin([0, 1]).all():
        raise ValueError("A valid space lacks a binary occupancy label")
    if valid[["frame_id", "space_id"]].duplicated().any():
        raise ValueError("Duplicate frame/space IDs")
    rows = valid.merge(frames, on="frame_id", validate="many_to_one")
    rows = rows.merge(splits, on="frame_id", validate="many_to_one")
    if len(rows) != len(valid):
        raise ValueError("Some valid spaces have no frame or split record")

    if output_dir is None:
        index_out = project_path(root, manifest["pklot_crop_index"])
        report_out = project_path(root, manifest["pklot_crop_report"])
    else:
        index_out = output_dir / "pklot_crop_index.parquet"
        report_out = output_dir / "pklot_crop_report.json"
    index_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.parent.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = {"wrong_label_dir": [], "missing": []}
    buffer: list[dict] = []
    ordered = rows.sort_values(["camera", "weather", "capture_date", "frame_id", "space_id"])
    with pq.ParquetWriter(index_out, SCHEMA, compression="zstd") as writer:
        for (camera, weather, capture_date), group in ordered.groupby(
            ["camera", "weather", "capture_date"], sort=False
        ):
            crop_camera = "PUC" if camera == "PUCPR" else camera
            day_folder = segmented_root / crop_camera / weather / capture_date
            names = {
                "Empty": _file_names(day_folder / "Empty"),
                "Occupied": _file_names(day_folder / "Occupied"),
            }
            for row in group.itertuples(index=False):
                relative = crop_relative_path(
                    segmented_relative, row.camera, row.weather, row.capture_date,
                    row.frame_id, row.space_id, int(row.occupied)
                )
                filename = relative.rsplit("/", 1)[-1]
                label_dir = "Occupied" if row.occupied == 1 else "Empty"
                other_dir = "Empty" if row.occupied == 1 else "Occupied"
                if filename in names[label_dir]:
                    status = "found"
                elif filename in names[other_dir]:
                    status = "wrong_label_dir"
                else:
                    status = "missing"
                counts[status] += 1
                if status != "found" and len(examples[status]) < 20:
                    examples[status].append(relative)
                buffer.append({
                    "frame_id": row.frame_id,
                    "space_id": str(row.space_id),
                    "occupied": int(row.occupied),
                    "split": row.split,
                    "external_split": row.external_split,
                    "crop_path": relative,
                    "crop_status": status,
                })
                if len(buffer) >= 50_000:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                    buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))

    report = {
        "rule": "PUCPR→PUC; date from filename-derived timestamp; Empty/Occupied from XML; space ID zero-padded to three digits",
        "expected_valid_spaces": int(len(valid)),
        "counts": dict(counts),
        "examples": examples,
        "index": str(index_out),
    }
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    cli.add_argument("--output-dir", type=Path, help="Override output directory for a diagnostic run")
    args = cli.parse_args()
    report = build_index(args.project_root.resolve(), args.output_dir)
    print(json.dumps({"expected_valid_spaces": report["expected_valid_spaces"],
                      "counts": report["counts"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
