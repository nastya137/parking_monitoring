"""Save visual checks of original PKLot XML annotations as PNG files.

Green = free (occupied=0), red = occupied (occupied=1), gray = unknown.
Coordinates are source-image pixels, not geographic coordinates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as PolygonPatch
from PIL import Image
from shapely import wkt
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from parking_monitoring.data.parse_pklot import parse_frame, project_path  # noqa: E402


SPECIAL = {
    "uppercase_Point": "UFPR04/Cloudy/2012-12-28/2012-12-28_09_50_05.jpg",
    "missing_occupied": "PUCPR/Cloudy/2012-09-12/2012-09-12_07_23_35.jpg",
    "missing_xml": "PUCPR/Sunny/2012-11-06/2012-11-06_18_48_46.jpg",
}


def select_examples(frames_root: Path) -> list[tuple[str, Path]]:
    """Choose one mid-sequence frame per camera/weather plus known edge cases."""
    chosen: list[tuple[str, Path]] = []
    for camera in ("PUCPR", "UFPR04", "UFPR05"):
        for weather in ("Cloudy", "Rainy", "Sunny"):
            candidates = sorted((frames_root / camera / weather).rglob("*.jpg"))
            if not candidates:
                raise FileNotFoundError(f"No frames in {camera}/{weather}")
            chosen.append((f"{camera}_{weather}", candidates[len(candidates) // 2]))
    for label, relative in SPECIAL.items():
        path = frames_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        chosen.append((label, path))
    return chosen


def render_frame(image_path: Path, frames_root: Path, project_root: Path, output: Path) -> dict:
    frame, spaces = parse_frame(image_path, frames_root, project_root)[:2]
    counts: Counter[str] = Counter()
    with Image.open(image_path) as image:
        fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
        ax.imshow(image)
    for space in spaces:
        label = space["occupied"]
        state = "unknown" if label is None else ("occupied" if label == 1 else "free")
        counts[state] += 1
        if not space["is_valid"]:
            counts["invalid"] += 1
        polygon_text = space["polygon_wkt_px"]
        if polygon_text is None:
            continue
        polygon = wkt.loads(polygon_text)
        color = {"free": "#16b957", "occupied": "#e12d35", "unknown": "#858585"}[state]
        coords = list(polygon.exterior.coords)
        ax.add_patch(PolygonPatch(coords, closed=True, facecolor=color, edgecolor=color,
                                  linewidth=1.4, alpha=0.35))
        center = polygon.representative_point()
        ax.text(center.x, center.y, str(space["space_id"]), color="white", fontsize=6,
                ha="center", va="center",
                bbox={"facecolor": color, "edgecolor": "none", "alpha": 0.8, "pad": 0.6})
    ax.set_xlim(0, frame["width"])
    ax.set_ylim(frame["height"], 0)
    ax.set_axis_off()
    title = f"{frame['camera']} / {frame['weather']} / {image_path.stem}"
    subtitle = (f"free: {counts['free']}   occupied: {counts['occupied']}   "
                f"unknown: {counts['unknown']}   XML: {frame['xml_status']}")
    fig.suptitle(title + "\n" + subtitle, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=100)
    plt.close(fig)
    return {
        "frame_id": frame["frame_id"],
        "image_path": frame["image_path"],
        "png": str(output),
        "xml_status": frame["xml_status"],
        "counts": dict(counts),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    cli.add_argument("--output-dir", type=Path, help="Override PNG output directory")
    args = cli.parse_args()
    root = args.project_root.resolve()
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    frames_root = project_path(root, config["data"]["pklot"]["frames"])
    output_dir = args.output_dir or root / "artifacts" / "data_quality" / "pklot_overlays"
    manifest = []
    for label, path in select_examples(frames_root):
        output = output_dir / f"{label}.png"
        item = render_frame(path, frames_root, root, output)
        item["case"] = label
        manifest.append(item)
        print(f"{label}: {item['counts']} -> {output}")
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
