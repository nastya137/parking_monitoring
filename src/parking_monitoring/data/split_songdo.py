"""Create a reproducible Songdo train/validation split without changing raw data.

The source provides no per-frame video/session ID. Contiguous numeric filename
blocks are a conservative proxy, not a proven video grouping. A small ID guard
removes nearby training images at validation-block boundaries. The author's
original test split is never used to choose validation groups.

Outputs: image-list manifests, assignment Parquet, report JSON, YOLO data YAML.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.model_selection import GroupShuffleSplit
import yaml


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_NAMES = ("train.txt", "validation.txt", "assignments.parquet", "report.json",
                "songdo_yolo.yaml", "label_preview.jpg")


def project_path(root: Path, configured: str) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else root / path


def collect_subset(songdo: Path, name: str, expected: int) -> pd.DataFrame:
    image_dir = songdo / name / "images"
    label_dir = songdo / name / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Missing images or labels for {name}")
    images = sorted(image_dir.glob("*.jpg"))
    labels = list(label_dir.glob("*.txt"))
    if len(images) != expected or len(labels) != expected:
        raise ValueError(f"Unexpected {name} counts: {len(images)} images, {len(labels)} YOLO labels; expected {expected}")
    stems = [p.stem for p in images]
    if any(not stem.isdecimal() for stem in stems):
        raise ValueError(f"Non-numeric {name} image filename")
    if len(set(stems)) != len(stems) or set(stems) != {p.stem for p in labels}:
        raise ValueError(f"Image/YOLO-label stems differ in {name}")
    return pd.DataFrame({"image_id": [int(s) for s in stems],
                         "image_path": [p.as_posix() for p in images],
                         "label_path": [(label_dir / f"{s}.txt").as_posix() for s in stems],
                         "source_subset": name})


def read_train_metadata(songdo: Path, train: pd.DataFrame) -> dict[str, tuple[int, int]]:
    coco = json.loads((songdo / "train" / "coco_annotations.json").read_text(encoding="utf-8"))
    metadata = {item["file_name"]: (int(item["width"]), int(item["height"]))
                for item in coco["images"]}
    if len(metadata) != len(train) or set(metadata) != {f"{number:05d}.jpg" for number in train.image_id}:
        raise ValueError("COCO image list disagrees with train/images")
    return metadata


def validate_labels(train: pd.DataFrame) -> tuple[np.ndarray, Counter]:
    """Validate every train YOLO box, returning per-image class counts."""
    per_image = np.zeros((len(train), 4), dtype=np.int32)
    totals: Counter = Counter()
    for i, path in enumerate(train.label_path):
        for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Expected 5 YOLO fields: {path}:{line_number}")
            try:
                label_number = int(fields[0])
                x, y, width, height = map(float, fields[1:])
            except ValueError as error:
                raise ValueError(f"Invalid YOLO value: {path}:{line_number}") from error
            if not (0 <= label_number < 4 and
                    np.isfinite([x, y, width, height]).all() and
                    0 < width <= 1 and 0 < height <= 1 and
                    0 <= x <= 1 and 0 <= y <= 1 and
                    x - width / 2 >= -1e-5 and x + width / 2 <= 1 + 1e-5 and
                    y - height / 2 >= -1e-5 and y + height / 2 <= 1 + 1e-5):
                raise ValueError(f"Out-of-bounds YOLO box: {path}:{line_number}")
            per_image[i, label_number] += 1
            totals[label_number] += 1
    return per_image, totals


def choose_groups(train: pd.DataFrame, class_counts: np.ndarray, block_size: int,
                  val_fraction: float, seed: int) -> np.ndarray:
    groups = ((train.image_id.to_numpy() - 1) // block_size).astype(int)
    splitter = GroupShuffleSplit(n_splits=100, test_size=val_fraction, random_state=seed)
    total = class_counts.sum(axis=0)
    best_score = float("inf")
    chosen = None
    for _, val_idx in splitter.split(train, groups=groups):
        fraction = len(val_idx) / len(train)
        class_fraction = class_counts[val_idx].sum(axis=0) / np.maximum(total, 1)
        score = abs(fraction - val_fraction) + np.mean(abs(class_fraction - val_fraction))
        if score < best_score:
            best_score, chosen = score, val_idx
    if chosen is None:
        raise RuntimeError("Failed to create validation groups")
    return np.asarray(chosen, dtype=int)


def render_preview(train: pd.DataFrame, out: Path, seed: int) -> None:
    """Draw YOLO labels on three deterministic examples from each split."""
    canvas = Image.new("RGB", (3 * 640, 2 * 420), "white")
    pen = ImageDraw.Draw(canvas)
    colors = ("#e53935", "#1e88e5", "#43a047", "#8e24aa")
    for row_number, split in enumerate(("train", "validation")):
        sample = train.loc[train.split == split].sample(n=3, random_state=seed)
        for col_number, item in enumerate(sample.itertuples(index=False)):
            with Image.open(item.image_path) as source:
                preview = source.convert("RGB")
                preview.thumbnail((620, 370), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(preview)
            for line in Path(item.label_path).read_text(encoding="utf-8").splitlines():
                label, x, y, width, height = map(float, line.split())
                draw.rectangle(((x-width/2) * preview.width, (y-height/2) * preview.height,
                                (x+width/2) * preview.width, (y+height/2) * preview.height),
                               outline=colors[int(label)], width=2)
            x0, y0 = col_number * 640 + 10, row_number * 420 + 30
            canvas.paste(preview, (x0, y0))
            pen.text((x0, row_number * 420 + 8), f"{split}: {item.image_id:05d}.jpg", fill="black")
    canvas.save(out / "label_preview.jpg", quality=88)


def split_songdo(root: Path, output_dir: Path | None, val_fraction: float,
                 block_size: int, guard_ids: int, seed: int, force: bool) -> dict:
    if not 0.05 <= val_fraction <= 0.3 or block_size < 2 or guard_ids < 0:
        raise ValueError("Use 0.05<=val_fraction<=0.30, block_size>=2 and guard_ids>=0")
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    songdo = project_path(root, config["data"]["songdo"]["root"])
    out = output_dir or project_path(root, config["data"]["processed"]) / "songdo" / "splits"
    if not force and any((out / name).exists() for name in OUTPUT_NAMES):
        raise FileExistsError(f"Split outputs already exist in {out}; use --force to replace")

    train = collect_subset(songdo, "train", 4335)
    test = collect_subset(songdo, "test", 1084)
    if set(train.image_id) & set(test.image_id):
        raise ValueError("Source train and test image IDs overlap")
    metadata = read_train_metadata(songdo, train)
    class_counts, _ = validate_labels(train)
    for label in range(4):
        train[f"class_{label}_boxes"] = class_counts[:, label]
    chosen = choose_groups(train, class_counts, block_size, val_fraction, seed)
    train["split"] = "train"
    train.loc[chosen, "split"] = "validation"
    train["id_block"] = ((train.image_id - 1) // block_size).astype(int)
    val_ids = sorted(train.loc[train.split == "validation", "image_id"].tolist())
    if guard_ids:
        for row in train.loc[train.split == "train"].itertuples():
            position = bisect_left(val_ids, row.image_id)
            neighbors = val_ids[max(0, position - 1):position + 1]
            if neighbors and min(abs(row.image_id - neighbor) for neighbor in neighbors) <= guard_ids:
                train.at[row.Index, "split"] = "excluded_guard"
    if train.loc[train.split == "train", "id_block"].isin(
        train.loc[train.split == "validation", "id_block"]).any():
        raise ValueError("Numeric ID block leaked across train and validation")
    if train.loc[train.split == "train"].empty or train.loc[train.split == "validation"].empty:
        raise ValueError("Empty train or validation after guard exclusion")

    # Spot-check actual image dimensions, including portrait images when present.
    sample_indices = np.linspace(0, len(train) - 1, num=min(20, len(train)), dtype=int)
    for item in train.iloc[sample_indices].itertuples(index=False):
        with Image.open(item.image_path) as image:
            expected = metadata[f"{item.image_id:05d}.jpg"]
            if image.size != expected:
                raise ValueError(f"Image size disagrees with COCO: {item.image_path}")

    test["split"] = "test"
    test["id_block"] = ((test.image_id - 1) // block_size).astype(int)
    for label in range(4):
        test[f"class_{label}_boxes"] = pd.NA  # Test labels stay unopened during model selection.
    assignment = pd.concat([train, test], ignore_index=True).sort_values("image_id").reset_index(drop=True)
    output_names = (songdo / "names.txt").read_text(encoding="utf-8").splitlines()
    if len(output_names) != 4:
        raise ValueError("Expected four Songdo class names")

    out.mkdir(parents=True, exist_ok=True)
    selected = {}
    for split, filename in (("train", "train.txt"), ("validation", "validation.txt")):
        images = assignment.loc[assignment.split == split, "image_path"].tolist()
        (out / filename).write_text("\n".join(images) + "\n", encoding="utf-8")
        selected[split] = images
    assignment.to_parquet(out / "assignments.parquet", index=False)
    render_preview(train, out, seed)
    yolo_config = {
        "path": songdo.as_posix(),
        "train": (out / "train.txt").resolve().as_posix(),
        "val": (out / "validation.txt").resolve().as_posix(),
        "test": "test/images",
        "nc": 4, "names": output_names,
    }
    (out / "songdo_yolo.yaml").write_text(yaml.safe_dump(yolo_config, allow_unicode=True,
                                                        sort_keys=False), encoding="utf-8")
    report = {
        "rule": "Numeric filename blocks; source video/session IDs unavailable",
        "source_train": len(train), "source_test_untouched": len(test),
        "train": len(selected["train"]), "validation": len(selected["validation"]),
        "excluded_guard": int((assignment.split == "excluded_guard").sum()),
        "val_fraction_of_source_train": round(len(selected["validation"]) / len(train), 4),
        "block_size": block_size, "guard_ids": guard_ids, "seed": seed,
        "class_boxes": {split: {output_names[label]: int(assignment.loc[assignment.split == split,
                                                                  f"class_{label}_boxes"].sum())
                                for label in range(4)} for split in ("train", "validation")},
        "groups_disjoint": True,
        "test_used_for_selection": False,
        "metadata_checked": "All train YOLO labels; COCO train image list; 20 image dimensions",
        "label_preview": str(out / "label_preview.jpg"),
        "limitation": "ID blocks are a proxy, not verified source videos. Original author test was randomly split and may contain nearby frames.",
        "yolo_config": str(out / "songdo_yolo.yaml"),
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--block-size", type=int, default=50)
    parser.add_argument("--guard-ids", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = split_songdo(args.project_root.resolve(), args.output_dir, args.val_fraction,
                          args.block_size, args.guard_ids, args.seed, args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
