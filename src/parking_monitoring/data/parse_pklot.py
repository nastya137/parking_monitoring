"""Index PKLot frames and XML parking spaces into portable Parquet manifests.

Pixel geometry uses (x, y), with the origin at the image's top-left corner,
x increasing rightward and y downward. Values are in source-image pixels.
PKLot has no geographic CRS; never interpret these polygons as lon/lat.

Run from any directory:
    python path/to/project/src/parking_monitoring/data/parse_pklot.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path

from lxml import etree
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Polygon
import yaml


FRAME_SCHEMA = pa.schema(
    [
        ("frame_id", pa.string()),
        ("image_path", pa.string()),
        ("xml_path", pa.string()),
        ("camera", pa.string()),
        ("weather", pa.string()),
        ("date", pa.string()),
        ("timestamp", pa.timestamp("s")),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("xml_status", pa.string()),
        ("space_count", pa.int32()),
    ]
)

SPACE_SCHEMA = pa.schema(
    [
        ("frame_id", pa.string()),
        ("space_id", pa.string()),
        ("occupied", pa.int8()),
        ("polygon_wkt_px", pa.string()),
        ("geometry_source", pa.string()),
        ("is_valid", pa.bool_()),
        ("validation_error", pa.string()),
    ]
)


def project_path(project_root: Path, value: str) -> Path:
    """Resolve a config path from the project root, never from the shell cwd."""
    candidate = Path(value)
    return candidate if candidate.is_absolute() else project_root / candidate


def _finite_float(value: str | None) -> float:
    if value is None:
        raise ValueError("missing numeric coordinate")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite numeric coordinate")
    return number


def _contour_points(space: etree._Element) -> list[tuple[float, float]]:
    contour = space.find("contour")
    if contour is None:
        return []
    # Both <point> and <Point> occur in the original PKLot XML.
    return [
        (_finite_float(node.get("x")), _finite_float(node.get("y")))
        for node in contour
        if isinstance(node.tag, str) and node.tag.lower() == "point"
    ]


def _rotated_rect_points(space: etree._Element) -> list[tuple[float, float]]:
    rect = space.find("rotatedRect")
    if rect is None:
        return []
    center, size, angle = rect.find("center"), rect.find("size"), rect.find("angle")
    if center is None or size is None or angle is None:
        raise ValueError("incomplete rotatedRect")
    cx, cy = _finite_float(center.get("x")), _finite_float(center.get("y"))
    width, height = _finite_float(size.get("w")), _finite_float(size.get("h"))
    degrees = _finite_float(angle.get("d"))
    if width <= 0 or height <= 0:
        raise ValueError("non-positive rotatedRect size")
    radians = math.radians(degrees)
    c, s = math.cos(radians), math.sin(radians)
    # OpenCV-style rotation in image coordinates (positive y points down).
    return [
        (cx + dx * c - dy * s, cy + dx * s + dy * c)
        for dx, dy in (
            (-width / 2, -height / 2),
            (width / 2, -height / 2),
            (width / 2, height / 2),
            (-width / 2, height / 2),
        )
    ]


def parse_space(
    space: etree._Element, frame_id: str, width: int, height: int
) -> dict[str, object]:
    """Retain imperfect annotations with an explicit validity flag."""
    problems: list[str] = []
    space_id = space.get("id")
    if not space_id:
        problems.append("missing_space_id")

    label = space.get("occupied")
    occupied = int(label) if label in ("0", "1") else None
    if occupied is None:
        problems.append("missing_or_invalid_occupied")

    points: list[tuple[float, float]] = []
    source = "none"
    try:
        points = _contour_points(space)
        if points:
            source = "contour"
        else:
            points = _rotated_rect_points(space)
            if points:
                source = "rotated_rect"
    except (ValueError, TypeError) as exc:
        problems.append(f"invalid_geometry_fields:{exc}")

    polygon_wkt = None
    if len(points) < 3:
        problems.append("missing_or_short_geometry")
    else:
        polygon = Polygon(points)
        if not polygon.is_valid or polygon.area <= 0:
            problems.append("invalid_polygon")
        elif any(x < 0 or x > width or y < 0 or y > height for x, y in points):
            problems.append("geometry_outside_image")
        else:
            polygon_wkt = polygon.wkt

    return {
        "frame_id": frame_id,
        "space_id": space_id,
        "occupied": occupied,
        "polygon_wkt_px": polygon_wkt,
        "geometry_source": source,
        "is_valid": not problems,
        "validation_error": ";".join(problems) if problems else None,
    }


def parse_frame(image_path: Path, frames_root: Path, project_root: Path):
    """Return one frame record and all its parking-space records."""
    relative = image_path.relative_to(frames_root)
    if len(relative.parts) != 4:
        raise ValueError(f"Unexpected PKLot layout: {relative}")
    camera, weather, date, _filename = relative.parts
    frame_id = f"{camera}/{weather}/{date}/{image_path.stem}"
    with Image.open(image_path) as image:
        width, height = image.size
    try:
        timestamp = datetime.strptime(image_path.stem, "%Y-%m-%d_%H_%M_%S")
    except ValueError:
        timestamp = None

    xml_path = image_path.with_suffix(".xml")
    frame = {
        "frame_id": frame_id,
        "image_path": image_path.relative_to(project_root).as_posix(),
        "xml_path": xml_path.relative_to(project_root).as_posix() if xml_path.exists() else None,
        "camera": camera,
        "weather": weather,
        "date": date,
        "timestamp": timestamp,
        "width": width,
        "height": height,
        "xml_status": "missing",
        "space_count": 0,
    }
    if not xml_path.exists():
        return frame, []

    try:
        parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
        root = etree.parse(str(xml_path), parser).getroot()
        if root.tag != "parking":
            raise ValueError(f"Unexpected XML root: {root.tag}")
        spaces = [parse_space(space, frame_id, width, height) for space in root.findall("space")]
    except (etree.XMLSyntaxError, OSError, ValueError) as exc:
        frame["xml_status"] = "parse_error"
        return frame, [], str(exc)

    frame["xml_status"] = "ok"
    frame["space_count"] = len(spaces)
    return frame, spaces


def _write_batch(writer: pq.ParquetWriter, rows: list[dict], schema: pa.Schema) -> None:
    if rows:
        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        rows.clear()


def build_index(project_root: Path, limit: int | None = None, output_dir: Path | None = None) -> dict:
    config_path = project_root / "configs" / "paths.yaml"
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    frames_root = project_path(project_root, config["data"]["pklot"]["frames"])
    if not frames_root.is_dir():
        raise FileNotFoundError(f"PKLot frames directory not found: {frames_root}")

    manifests = config["manifests"]
    if output_dir is None:
        frames_out = project_path(project_root, manifests["pklot_frames"])
        spaces_out = project_path(project_root, manifests["pklot_spaces"])
        report_out = project_path(project_root, manifests["pklot_parse_report"])
    else:
        frames_out = output_dir / "pklot_frames.parquet"
        spaces_out = output_dir / "pklot_spaces.parquet"
        report_out = output_dir / "pklot_parse_report.json"
    for target in (frames_out, spaces_out, report_out):
        target.parent.mkdir(parents=True, exist_ok=True)

    images = sorted(frames_root.rglob("*.jpg"))
    all_image_stems = {path.with_suffix("") for path in images} if limit is None else None
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        images = images[:limit]
    if not images:
        raise FileNotFoundError(f"No PKLot JPG frames found in {frames_root}")

    totals: Counter[str] = Counter()
    cameras: Counter[str] = Counter()
    weather: Counter[str] = Counter()
    issue_examples: dict[str, list[str]] = {}
    if all_image_stems is not None:
        orphan_xml = sorted(
            path for path in frames_root.rglob("*.xml")
            if path.with_suffix("") not in all_image_stems
        )
        totals["orphan_xml"] = len(orphan_xml)
        issue_examples["orphan_xml"] = [
            path.relative_to(frames_root).as_posix() for path in orphan_xml[:10]
        ]
    frame_rows: list[dict] = []
    space_rows: list[dict] = []

    with pq.ParquetWriter(frames_out, FRAME_SCHEMA, compression="zstd") as frames_writer, \
         pq.ParquetWriter(spaces_out, SPACE_SCHEMA, compression="zstd") as spaces_writer:
        for image_path in images:
            try:
                result = parse_frame(image_path, frames_root, project_root)
            except (OSError, ValueError) as exc:
                totals["unreadable_image_or_layout"] += 1
                issue_examples.setdefault("unreadable_image_or_layout", []).append(str(image_path))
                if len(issue_examples["unreadable_image_or_layout"]) > 10:
                    issue_examples["unreadable_image_or_layout"].pop()
                continue
            frame, spaces = result[:2]
            if len(result) == 3:
                issue_examples.setdefault("xml_parse_error", []).append(f"{frame['frame_id']}: {result[2]}")
                issue_examples["xml_parse_error"] = issue_examples["xml_parse_error"][:10]
            if frame["xml_status"] == "missing":
                examples = issue_examples.setdefault("missing_xml", [])
                if len(examples) < 10:
                    examples.append(frame["frame_id"])
            frame_rows.append(frame)
            space_rows.extend(spaces)
            totals["frames"] += 1
            totals[f"xml_{frame['xml_status']}"] += 1
            cameras[frame["camera"]] += 1
            weather[frame["weather"]] += 1
            if frame["timestamp"] is None:
                totals["invalid_timestamp"] += 1
            totals["spaces"] += len(spaces)
            for space in spaces:
                totals["valid_spaces" if space["is_valid"] else "invalid_spaces"] += 1
                totals[f"occupied_{space['occupied']}"] += 1
                totals[f"geometry_{space['geometry_source']}"] += 1
                if space["validation_error"]:
                    for issue in space["validation_error"].split(";"):
                        totals[f"issue_{issue}"] += 1
                        examples = issue_examples.setdefault(issue, [])
                        if len(examples) < 10:
                            examples.append(f"{space['frame_id']}#{space['space_id']}")
            if len(frame_rows) >= 500:
                _write_batch(frames_writer, frame_rows, FRAME_SCHEMA)
                _write_batch(spaces_writer, space_rows, SPACE_SCHEMA)
        _write_batch(frames_writer, frame_rows, FRAME_SCHEMA)
        _write_batch(spaces_writer, space_rows, SPACE_SCHEMA)

    report = {
        "coordinate_rule": "image pixel x right, y down; origin top-left; no CRS",
        "sample_limit": limit,
        "totals": dict(totals),
        "cameras": dict(cameras),
        "weather": dict(weather),
        "issue_examples": issue_examples,
        "outputs": {
            "frames": str(frames_out),
            "spaces": str(spaces_out),
        },
    }
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    cli.add_argument("--limit", type=int, help="Process only the first N frames for a smoke test")
    cli.add_argument("--output-dir", type=Path, help="Override output directory (useful for a smoke test)")
    args = cli.parse_args()
    result = build_index(args.project_root.resolve(), args.limit, args.output_dir)
    print(json.dumps(result["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
