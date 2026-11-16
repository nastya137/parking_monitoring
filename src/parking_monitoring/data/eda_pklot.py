"""Reproducible exploratory analysis of PKLot and its verified crop index.

Outputs go to artifacts/eda. Full counts use every indexed record; image
dimensions and the example gallery use a fixed, stratified sample of crops.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import yaml


ROOT = Path(__file__).resolve().parents[3]
COLORS = {0: "#19a55b", 1: "#d64045"}
CAMERAS = ("PUCPR", "UFPR04", "UFPR05")
WEATHER = ("Cloudy", "Rainy", "Sunny")
SPLITS = ("train", "validation", "test")


def path_from_config(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def sample_crops(crops: pd.DataFrame, per_group: int, seed: int) -> pd.DataFrame:
    """Take the same number of found crops per camera and occupancy class."""
    found = crops.loc[crops.crop_status == "found"]
    parts = []
    for camera in CAMERAS:
        for occupied in (0, 1):
            group = found.loc[(found.camera == camera) & (found.occupied == occupied)]
            if group.empty:
                raise ValueError(f"No found crops for {camera}/{occupied}")
            parts.append(group.sample(n=min(per_group, len(group)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def build_eda(root: Path, output_dir: Path | None = None, per_group: int = 300, seed: int = 42) -> dict:
    if per_group < 2:
        raise ValueError("per_group must be at least 2 for the gallery")
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    manifest = config["manifests"]
    frames = pd.read_parquet(path_from_config(root, manifest["pklot_frames"]),
                             columns=["frame_id", "camera", "weather", "timestamp", "xml_status"])
    spaces = pd.read_parquet(path_from_config(root, manifest["pklot_spaces"]),
                             columns=["frame_id", "occupied", "is_valid"])
    splits = pd.read_parquet(path_from_config(root, manifest["pklot_split"]),
                             columns=["frame_id", "capture_date", "split", "external_split"])
    crops = pd.read_parquet(path_from_config(root, manifest["pklot_crop_index"]),
                            columns=["frame_id", "space_id", "occupied", "split", "crop_path", "crop_status"])
    if frames.frame_id.duplicated().any() or splits.frame_id.duplicated().any():
        raise ValueError("Frame IDs must be unique in frames and splits")
    if len(frames) != len(splits) or len(crops) != int(spaces.is_valid.sum()):
        raise ValueError("Manifests do not describe the same PKLot version")

    frame_info = frames.merge(splits, on="frame_id", validate="one_to_one")
    valid = spaces.loc[spaces.is_valid == True].merge(
        frame_info[["frame_id", "camera", "weather", "capture_date", "split"]],
        on="frame_id", validate="many_to_one"
    )
    if not valid.occupied.isin([0, 1]).all():
        raise ValueError("Valid spots must have binary labels")
    valid["occupied"] = valid.occupied.astype(int)
    crops = crops.merge(frame_info[["frame_id", "camera", "weather"]],
                        on="frame_id", validate="many_to_one")

    out = output_dir or path_from_config(root, config["outputs"]["artifacts"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)

    # Counts are computed on all valid XML labels; crop availability is separate.
    by_camera = valid.groupby(["camera", "occupied"]).size().unstack(fill_value=0).reindex(CAMERAS)
    by_weather = valid.groupby(["weather", "occupied"]).size().unstack(fill_value=0).reindex(WEATHER)
    by_split = valid.groupby(["split", "occupied"]).size().unstack(fill_value=0).reindex(SPLITS)
    by_camera_weather = valid.groupby(["camera", "weather"]).occupied.agg(["sum", "count"])
    by_camera_weather["rate"] = by_camera_weather["sum"] / by_camera_weather["count"]
    daily_frames = frame_info.groupby(["camera", "capture_date"]).size().rename("frames").reset_index()
    crop_status = crops.groupby(["camera", "crop_status"]).size().rename("spaces").reset_index()

    by_camera.rename(columns={0: "free", 1: "occupied"}).to_parquet(out / "tables" / "labels_by_camera.parquet")
    by_weather.rename(columns={0: "free", 1: "occupied"}).to_parquet(out / "tables" / "labels_by_weather.parquet")
    by_split.rename(columns={0: "free", 1: "occupied"}).to_parquet(out / "tables" / "labels_by_split.parquet")
    daily_frames.to_parquet(out / "tables" / "daily_frames.parquet", index=False)
    crop_status.to_parquet(out / "tables" / "crop_status_by_camera.parquet", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(CAMERAS))
    for offset, label, name in ((-0.2, 0, "Free"), (0.2, 1, "Occupied")):
        bars = ax.bar(x + offset, by_camera[label] / 1000, 0.38, label=name, color=COLORS[label])
        ax.bar_label(bars, fmt="%.0f", padding=2)
    ax.set_xticks(x, CAMERAS)
    ax.set_ylabel("Valid parking-space observations, thousands")
    ax.set_title("PKLot occupancy by camera")
    ax.legend()
    save_plot(fig, out / "01_class_balance.png")

    heat = by_camera_weather["rate"].unstack().reindex(index=CAMERAS, columns=WEATHER)
    counts = by_camera_weather["count"].unstack().reindex(index=CAMERAS, columns=WEATHER)
    fig, ax = plt.subplots(figsize=(8, 4))
    image = ax.imshow(heat.to_numpy(), cmap="RdYlGn_r", vmin=0, vmax=1)
    ax.set_xticks(range(len(WEATHER)), WEATHER)
    ax.set_yticks(range(len(CAMERAS)), CAMERAS)
    ax.set_title("Occupied share by camera and weather")
    for i in range(len(CAMERAS)):
        for j in range(len(WEATHER)):
            ax.text(j, i, f"{heat.iloc[i,j]:.1%}\n(n={counts.iloc[i,j]:,})",
                    ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, label="Occupied share")
    save_plot(fig, out / "02_camera_weather.png")

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for camera, ax in zip(CAMERAS, axes):
        series = daily_frames.loc[daily_frames.camera == camera]
        ax.bar(pd.to_datetime(series.capture_date), series.frames, width=0.8, color="#4876aa")
        ax.set_ylabel(camera)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_title("Original frames by actual capture date")
    axes[-1].set_xlabel("Date")
    fig.autofmt_xdate()
    save_plot(fig, out / "03_frames_by_date.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(SPLITS))
    for offset, label, name in ((-0.2, 0, "Free"), (0.2, 1, "Occupied")):
        ax.bar(x + offset, by_split[label] / 1000, 0.38, label=name, color=COLORS[label])
    ax.set_xticks(x, SPLITS)
    ax.set_ylabel("Valid parking-space observations, thousands")
    ax.set_title("Class balance in the chronological frame split")
    ax.legend()
    save_plot(fig, out / "04_split_balance.png")

    selected = sample_crops(crops, per_group, seed)
    size_records = []
    unreadable_examples = []
    unreadable_count = 0
    for row in selected.itertuples(index=False):
        try:
            with Image.open(root / row.crop_path) as image:
                width, height = image.size
                image.verify()
        except (OSError, ValueError, UnidentifiedImageError):
            unreadable_count += 1
            if len(unreadable_examples) < 20:
                unreadable_examples.append(row.crop_path)
            continue
        size_records.append({"camera": row.camera, "occupied": int(row.occupied),
                             "width": width, "height": height, "area": width * height})
    sizes = pd.DataFrame(size_records)
    if sizes.empty:
        raise ValueError("No sampled crops could be read")
    sizes.to_parquet(out / "tables" / "crop_size_sample.parquet", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for camera in CAMERAS:
        subset = sizes.loc[sizes.camera == camera]
        axes[0].scatter(subset.width, subset.height, s=9, alpha=0.35, label=camera)
    axes[0].set(xlabel="Width (px)", ylabel="Height (px)", title="Crop dimensions (stratified sample)")
    axes[0].legend()
    axes[1].hist(sizes.area, bins=35, color="#4876aa")
    axes[1].set(xlabel="Area (pixels)", ylabel="Crops", title="Crop area (stratified sample)")
    save_plot(fig, out / "05_crop_sizes.png")

    fig, axes = plt.subplots(3, 4, figsize=(10, 9))
    for i, camera in enumerate(CAMERAS):
        for j, occupied in enumerate((0, 1)):
            group = selected.loc[(selected.camera == camera) & (selected.occupied == occupied)]
            for k, (_, row) in enumerate(group.head(2).iterrows()):
                ax = axes[i, j * 2 + k]
                with Image.open(root / row.crop_path) as image:
                    ax.imshow(image.convert("RGB"))
                ax.set_title(f"{camera} / {'occupied' if occupied else 'free'}", fontsize=9)
                ax.axis("off")
    fig.suptitle("Provided PKLot crops: two examples per camera and class")
    save_plot(fig, out / "06_crop_gallery.png")

    summary = {
        "source": "PKLot XML and project manifests",
        "frames": int(len(frames)),
        "frames_with_xml": int((frames.xml_status == "ok").sum()),
        "all_spot_records": int(len(spaces)),
        "valid_spot_records": int(len(valid)),
        "invalid_spot_records": int((~spaces.is_valid).sum()),
        "valid_free": int((valid.occupied == 0).sum()),
        "valid_occupied": int((valid.occupied == 1).sum()),
        "occupied_fraction": round(float(valid.occupied.mean()), 4),
        "crop_status": {str(key): int(value) for key, value in crops.crop_status.value_counts().items()},
        "crop_size_sample": {"per_camera_class_requested": per_group, "seed": seed,
                             "readable": int(len(sizes)), "unreadable": unreadable_count,
                             "width_min": int(sizes.width.min()), "width_median": float(sizes.width.median()),
                             "width_max": int(sizes.width.max()), "height_min": int(sizes.height.min()),
                             "height_median": float(sizes.height.median()), "height_max": int(sizes.height.max())},
        "unreadable_examples": unreadable_examples,
        "notes": ["Counts use all valid XML labels; crop dimensions use a stratified sample.",
                  "Crop status found is required for training on provided crop files.",
                  "Capture date comes from the image filename, not the source folder."],
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root", type=Path, default=ROOT)
    cli.add_argument("--output-dir", type=Path)
    cli.add_argument("--per-group", type=int, default=300)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    result = build_eda(args.project_root.resolve(), args.output_dir, args.per_group, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
