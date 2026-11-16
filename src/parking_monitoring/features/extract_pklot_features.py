"""Extract aligned PKLot crop features and row metadata.

Default: a reproducible, camera/class-stratified subset and compact image
features. Optional ResNet18 embeddings require local ImageNet weights or
--download-weights. The saved .npy row i corresponds to Parquet row i.

Examples (from project root):
  python src/parking_monitoring/features/extract_pklot_features.py
  python src/parking_monitoring/features/extract_pklot_features.py --mode resnet18 --download-weights
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import yaml


ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("train", "validation", "test")
CAMERAS = ("PUCPR", "UFPR04", "UFPR05")
FEATURE_DIM = 16 * 16 + 3 * 16 + 3 * 2


def project_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_rows(root: Path, config: dict) -> pd.DataFrame:
    manifests = config["manifests"]
    crops = pd.read_parquet(project_path(root, manifests["pklot_crop_index"]),
                            columns=["frame_id", "space_id", "occupied", "split",
                                     "external_split", "crop_path", "crop_status"])
    frames = pd.read_parquet(project_path(root, manifests["pklot_split"]),
                             columns=["frame_id", "camera", "capture_date", "split", "external_split"])
    if frames.frame_id.duplicated().any() or crops[["frame_id", "space_id"]].duplicated().any():
        raise ValueError("Duplicate frame or frame/space keys in the source manifests")
    if not frames.split.isin(SPLITS).all() or not crops.occupied.isin((0, 1)).all():
        raise ValueError("Unexpected split or occupancy label")
    rows = crops.loc[crops.crop_status == "found"].drop(columns="crop_status").merge(
        frames, on="frame_id", how="left", validate="many_to_one", suffixes=("", "_frame")
    )
    if len(rows) != int((crops.crop_status == "found").sum()):
        raise ValueError("Some crop rows were lost in the split join")
    if rows[["camera", "capture_date", "split_frame", "external_split_frame"]].isna().any().any():
        raise ValueError("A found crop has no matching split frame")
    if (rows.split != rows.split_frame).any() or (rows.external_split != rows.external_split_frame).any():
        raise ValueError("Crop index and frame split disagree")
    rows = rows.drop(columns=["split_frame", "external_split_frame"])
    if not rows.camera.isin(CAMERAS).all():
        raise ValueError("Unknown camera in the split manifest")
    return rows


def select_rows(rows: pd.DataFrame, caps: dict[str, int], seed: int) -> pd.DataFrame:
    """Select at most cap rows per split, equally across six camera/class groups."""
    parts = []
    for split in SPLITS:
        subset = rows.loc[rows.split == split]
        cap = caps[split]
        if cap < 0:
            raise ValueError("Split caps must be nonnegative (zero means all rows)")
        if 0 < cap < 6:
            raise ValueError("A positive split cap must be at least 6 for camera/class strata")
        per_group = (cap // 6) if cap else None
        for camera in CAMERAS:
            for occupied in (0, 1):
                group = subset.loc[(subset.camera == camera) & (subset.occupied == occupied)]
                if group.empty:
                    raise ValueError(f"Empty group: {split}/{camera}/{occupied}")
                count = len(group) if per_group is None else min(per_group, len(group))
                parts.append(group.sample(n=count, random_state=seed))
    return pd.concat(parts, ignore_index=True).sort_values(
        ["split", "camera", "frame_id", "space_id"], kind="stable"
    ).reset_index(drop=True)


def handcrafted(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray = np.asarray(image.convert("L").resize((16, 16), Image.Resampling.BILINEAR),
                      dtype=np.float32).reshape(-1) / 255.0
    hist = np.concatenate([np.histogram(rgb[:, :, c], bins=16, range=(0, 1))[0]
                           for c in range(3)]).astype(np.float32) / 4096.0
    stats = np.concatenate([rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1))])
    return np.concatenate((gray, hist, stats)).astype(np.float32)


def make_model(weights_path: Path | None, download_weights: bool, device: str):
    import torch
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    if (weights_path is None) == (not download_weights):
        raise ValueError("For ResNet18 specify exactly one of --weights or --download-weights")
    if download_weights:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        weight_source = "torchvision ResNet18_Weights.DEFAULT"
    else:
        model = resnet18(weights=None)
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        weight_source = str(weights_path)
    model.fc = nn.Identity()
    model.eval().to(device)
    return model, weight_source


def extract(root: Path, mode: str, caps: dict[str, int], seed: int,
            batch_size: int, weights: Path | None, download_weights: bool,
            device: str, output_dir: Path | None, force: bool) -> dict:
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    rows = select_rows(load_rows(root, config), caps, seed)
    out = output_dir or project_path(root, config["data"]["processed"]) / "features" / "pklot" / mode
    out.mkdir(parents=True, exist_ok=True)
    matrix_path, metadata_path, report_path = (out / "X.npy", out / "rows.parquet", out / "report.json")
    if not force and any(p.exists() for p in (matrix_path, metadata_path, report_path)):
        raise FileExistsError(f"Output exists in {out}; pass --force to replace it")

    model = None
    weight_source = None
    if mode == "resnet18":
        import torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        model, weight_source = make_model(weights, download_weights, device)
        from torchvision.models import ResNet18_Weights
        transform = ResNet18_Weights.DEFAULT.transforms()
        dim = 512
    else:
        dim = FEATURE_DIM

    # A memory-mapped .npy keeps the full-data option within ordinary RAM.
    matrix = np.lib.format.open_memmap(matrix_path, mode="w+", dtype=np.float32,
                                       shape=(len(rows), dim))
    readable = np.zeros(len(rows), dtype=bool)
    errors = []
    try:
        for start in range(0, len(rows), batch_size):
            block = rows.iloc[start:start + batch_size]
            tensors, positions = [], []
            for position, row in zip(range(start, start + len(block)), block.itertuples(index=False)):
                try:
                    with Image.open(root / row.crop_path) as source:
                        if mode == "handcrafted":
                            matrix[position] = handcrafted(source)
                        else:
                            tensors.append(transform(ImageOps.exif_transpose(source).convert("RGB")))
                            positions.append(position)
                    readable[position] = True
                except (OSError, ValueError) as error:
                    matrix[position] = np.nan
                    if len(errors) < 20:
                        errors.append({"crop_path": row.crop_path, "error": str(error)})
            if tensors:
                import torch
                with torch.inference_mode():
                    batch = torch.stack(tensors).to(device)
                    matrix[positions] = model(batch).cpu().numpy()
            if (start // batch_size) % max(1, 2000 // batch_size) == 0:
                print(f"Processed {min(start + batch_size, len(rows)):,}/{len(rows):,} crops", flush=True)
        matrix.flush()
        rows = rows[["frame_id", "space_id", "camera", "capture_date", "occupied",
                     "split", "external_split", "crop_path"]].copy()
        rows["read_ok"] = readable
        rows.to_parquet(metadata_path, index=False)
        report = {
            "mode": mode, "feature_dim": dim, "weight_source": weight_source,
            "selected_rows": len(rows), "readable_rows": int(readable.sum()),
            "failed_rows": int((~readable).sum()), "error_examples": errors,
            "seed": seed, "caps_per_split": caps,
            "split_counts": {str(k): int(v) for k, v in rows.split.value_counts().items()},
            "alignment": "X.npy row i corresponds to rows.parquet row i; use read_ok=True",
            "matrix": str(matrix_path), "metadata": str(metadata_path),
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        del matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--mode", choices=("handcrafted", "resnet18"), default="handcrafted")
    parser.add_argument("--max-train", type=int, default=24000)
    parser.add_argument("--max-validation", type=int, default=6000)
    parser.add_argument("--max-test", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--download-weights", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.mode == "handcrafted" and (args.weights or args.download_weights):
        parser.error("Weights are only used with --mode resnet18")
    caps = dict(zip(SPLITS, (args.max_train, args.max_validation, args.max_test)))
    result = extract(args.project_root.resolve(), args.mode, caps, args.seed,
                     args.batch_size, args.weights, args.download_weights,
                     args.device, args.output_dir, args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
