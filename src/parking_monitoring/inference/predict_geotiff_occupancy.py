"""Run the Songdo YOLO detector on a georeferenced parking scene.

The script detects vehicles in the annotated GeoTIFF region, assigns every
detection to the parking polygon with the largest pixel-space overlap, and
exports model-derived occupancy as CSV, GeoJSON, a PNG overlay, an HTML map,
and evaluation metrics against the manual development reference.

Run from the project root:
    python src/parking_monitoring/inference/predict_geotiff_occupancy.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import folium
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
import rasterio
from rasterio.windows import Window
from shapely.geometry import Polygon, box, mapping
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from ultralytics import YOLO
import yaml


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS = Path("artifacts/yolo/songdo_full/weights/best.pt")
DEFAULT_OUTPUT = Path("artifacts/inference/geotiff/parking_spots/central_v1")


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rgb_from_raster(src: rasterio.DatasetReader, window: Window) -> np.ndarray:
    data = src.read(window=window)
    if data.shape[0] < 3:
        raise ValueError("The detector requires an RGB raster with at least three bands")
    rgb = np.moveaxis(data[:3], 0, -1)
    if rgb.dtype != np.uint8:
        finite = rgb[np.isfinite(rgb)]
        if finite.size == 0:
            raise ValueError("Raster contains no finite RGB values")
        low, high = np.percentile(finite, (1, 99))
        rgb = np.clip((rgb - low) / max(high - low, 1e-9) * 255, 0, 255).astype(np.uint8)
    return rgb


def geo_polygon(points: Iterable[tuple[float, float]], src: rasterio.DatasetReader,
                transformer: Transformer) -> Polygon:
    coordinates = []
    for x, y in points:
        projected_x, projected_y = src.transform * (x, y)
        coordinates.append(transformer.transform(projected_x, projected_y))
    polygon = Polygon(coordinates)
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError("Pixel polygon became invalid after reprojection")
    return polygon


def metrics(reference: list[int], predicted: list[int]) -> dict:
    return {
        "accuracy": float(accuracy_score(reference, predicted)),
        "precision_occupied": float(precision_score(reference, predicted, zero_division=0)),
        "recall_occupied": float(recall_score(reference, predicted, zero_division=0)),
        "f1_occupied": float(f1_score(reference, predicted, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(reference, predicted, labels=[0, 1]).tolist(),
    }


def draw_overlay(rgb: np.ndarray, crop_origin: tuple[int, int], spaces: list[dict],
                 detections: list[dict], path: Path) -> None:
    scale = 2
    image = Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale),
                                        Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(image, "RGBA")
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        small = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
        small = font
    ox, oy = crop_origin

    def local(points):
        return [((x - ox) * scale, (y - oy) * scale) for x, y in points]

    for item in spaces:
        colour = (220, 50, 55) if item["predicted_occupied"] else (20, 170, 80)
        points = local(item["polygon_px"])
        draw.polygon(points, fill=(*colour, 45))
        draw.line(points + [points[0]], fill=(*colour, 255), width=4)
        x, y = points[0]
        label = f"{item['space_id']} P{item['predicted_occupied']}/R{item['reference_occupied']}"
        draw.text((x + 3, y + 2), label, font=small, fill=(255, 255, 255, 255),
                  stroke_width=2, stroke_fill=(0, 0, 0, 220))

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy_px"]
        rectangle = ((x1 - ox) * scale, (y1 - oy) * scale,
                     (x2 - ox) * scale, (y2 - oy) * scale)
        assigned = detection["assigned_space_id"] is not None
        colour = (45, 120, 245, 255) if assigned else (245, 160, 30, 255)
        draw.rectangle(rectangle, outline=colour, width=4)
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        if assigned:
            label += f" -> {detection['assigned_space_id']}"
        draw.text((rectangle[0] + 3, max(0, rectangle[1] - 20)), label, font=font,
                  fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 220))
    image.save(path)


def build_map(spaces_geojson: dict, detections_geojson: dict, roi_rgb: np.ndarray,
              roi_bounds: list[list[float]], output: Path) -> None:
    south, west = roi_bounds[0]
    north, east = roi_bounds[1]
    parking_map = folium.Map(location=[(south + north) / 2, (west + east) / 2],
                             zoom_start=20, tiles="OpenStreetMap", control_scale=True)
    folium.raster_layers.ImageOverlay(
        image=roi_rgb,
        bounds=roi_bounds,
        opacity=0.82,
        name="GeoTIFF ROI",
        zindex=1,
    ).add_to(parking_map)

    def style(feature):
        occupied = feature["properties"]["predicted_occupied"]
        return {"color": "#d62828" if occupied else "#169c50",
                "fillColor": "#d62828" if occupied else "#169c50",
                "weight": 3, "fillOpacity": 0.32}

    fields = ["space_id", "predicted_state", "prediction_confidence",
              "reference_state", "is_correct", "detected_vehicle_count"]
    aliases = ["Место", "Прогноз", "Уверенность", "Эталон", "Верно", "Машин"]
    folium.GeoJson(
        spaces_geojson,
        name="Model occupancy",
        style_function=style,
        tooltip=folium.GeoJsonTooltip(fields=fields, aliases=aliases, localize=True),
    ).add_to(parking_map)
    folium.GeoJson(
        detections_geojson,
        name="YOLO detections",
        style_function=lambda _: {"color": "#1769e0", "weight": 2, "fillOpacity": 0.05},
        tooltip=folium.GeoJsonTooltip(
            fields=["class_name", "confidence", "assigned_space_id", "overlap_box_fraction"],
            aliases=["Класс", "Уверенность", "Место", "Доля bbox в месте"],
            localize=True,
        ),
    ).add_to(parking_map)
    folium.LayerControl(collapsed=False).add_to(parking_map)
    parking_map.fit_bounds(roi_bounds)
    parking_map.save(output)


def run(args: argparse.Namespace) -> dict:
    root = args.project_root.resolve()
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    geo_config = config["geotiff_annotations"]
    image_path = resolve(root, args.image or geo_config["image"])
    manual_path = resolve(root, args.manual or geo_config["manual"])
    weights_path = resolve(root, args.weights)
    output = resolve(root, args.output)
    expected_outputs = [output / name for name in (
        "occupancy.csv", "parking_occupancy.geojson", "detections.geojson",
        "metrics.json", "report.json", "prediction_overlay.png", "occupancy_map.html", "roi.png")]
    if not args.force and any(path.exists() for path in expected_outputs):
        raise FileExistsError(f"Inference output exists in {output}; pass --force to replace it")
    if not image_path.is_file() or not manual_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError("GeoTIFF, manual annotation, or YOLO weights are missing")

    manual = json.loads(manual_path.read_text(encoding="utf-8"))
    if sha256(image_path) != manual["source"]["sha256"]:
        raise ValueError("GeoTIFF hash differs from the annotated source")
    output.mkdir(parents=True, exist_ok=True)

    with rasterio.open(image_path) as src:
        if (src.width, src.height) != (manual["source"]["width"], manual["source"]["height"]):
            raise ValueError("GeoTIFF dimensions differ from the annotated source")
        x0, y0, x1, y1 = manual["coverage"]["roi_bbox_xyxy_px"]
        padding = args.padding
        view_x0, view_y0 = max(0, x0 - padding), max(0, y0 - padding)
        view_x1, view_y1 = min(src.width, x1 + padding), min(src.height, y1 + padding)
        view_window = Window(view_x0, view_y0, view_x1 - view_x0, view_y1 - view_y0)
        view_rgb = rgb_from_raster(src, view_window)
        if args.scope == "full":
            infer_x0, infer_y0, infer_x1, infer_y1 = 0, 0, src.width, src.height
        else:
            infer_x0, infer_y0, infer_x1, infer_y1 = view_x0, view_y0, view_x1, view_y1
        inference_window = Window(infer_x0, infer_y0, infer_x1 - infer_x0, infer_y1 - infer_y0)
        inference_rgb = rgb_from_raster(src, inference_window)
        roi_rgb = rgb_from_raster(src, Window(x0, y0, x1 - x0, y1 - y0))
        Image.fromarray(roi_rgb).save(output / "roi.png")

        model = YOLO(weights_path)
        result = model.predict(
            source=inference_rgb,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            device=args.device,
            agnostic_nms=True,
            verbose=False,
        )[0]
        class_names = result.names
        boxes = result.boxes
        xyxy = boxes.xyxy.detach().cpu().numpy() if boxes is not None else np.empty((0, 4))
        confidences = boxes.conf.detach().cpu().numpy() if boxes is not None else np.empty(0)
        classes = boxes.cls.detach().cpu().numpy().astype(int) if boxes is not None else np.empty(0, dtype=int)

        space_polygons = {item["space_id"]: Polygon(item["polygon_px"]) for item in manual["spaces"]}
        detections = []
        for number, (bounds, confidence, class_id) in enumerate(zip(xyxy, confidences, classes), 1):
            full = [float(bounds[0] + infer_x0), float(bounds[1] + infer_y0),
                    float(bounds[2] + infer_x0), float(bounds[3] + infer_y0)]
            detection_polygon = box(*full)
            overlaps = {space_id: polygon.intersection(detection_polygon).area
                        for space_id, polygon in space_polygons.items()}
            best_space = max(overlaps, key=overlaps.get)
            overlap_area = overlaps[best_space]
            overlap_box_fraction = overlap_area / detection_polygon.area if detection_polygon.area else 0.0
            overlap_space_fraction = overlap_area / space_polygons[best_space].area
            center_inside = space_polygons[best_space].covers(detection_polygon.centroid)
            assigned = best_space if (center_inside or overlap_box_fraction >= args.min_overlap) else None
            detections.append({
                "detection_id": f"D{number:03d}",
                "class_id": int(class_id),
                "class_name": str(class_names[int(class_id)]),
                "confidence": round(float(confidence), 6),
                "bbox_xyxy_px": [round(value, 3) for value in full],
                "assigned_space_id": assigned,
                "center_inside_assigned_space": bool(center_inside) if assigned else False,
                "overlap_box_fraction": round(float(overlap_box_fraction), 6),
                "overlap_space_fraction": round(float(overlap_space_fraction), 6),
            })

        by_space = {space_id: [] for space_id in space_polygons}
        for detection in detections:
            if detection["assigned_space_id"] is not None:
                by_space[detection["assigned_space_id"]].append(detection)

        spaces = []
        reference, predicted = [], []
        for item in manual["spaces"]:
            assigned = by_space[item["space_id"]]
            pred = int(bool(assigned))
            ref = int(item["occupied"])
            reference.append(ref)
            predicted.append(pred)
            spaces.append({
                **item,
                "reference_occupied": ref,
                "reference_state": "occupied" if ref else "free",
                "predicted_occupied": pred,
                "predicted_state": "occupied" if pred else "free",
                "prediction_confidence": round(max((d["confidence"] for d in assigned), default=0.0), 6),
                "detected_vehicle_count": len(assigned),
                "detection_ids": [d["detection_id"] for d in assigned],
                "is_correct": pred == ref,
            })

        transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
        space_features = []
        for item in spaces:
            polygon = geo_polygon(item["polygon_px"], src, transformer)
            properties = {key: value for key, value in item.items() if key != "polygon_px"}
            properties["pixel_vertices"] = item["polygon_px"]
            space_features.append({"type": "Feature", "geometry": mapping(polygon),
                                   "properties": properties})
        spaces_geojson = {"type": "FeatureCollection", "features": space_features}

        detection_features = []
        for detection in detections:
            x_min, y_min, x_max, y_max = detection["bbox_xyxy_px"]
            polygon = geo_polygon([(x_min, y_min), (x_max, y_min),
                                   (x_max, y_max), (x_min, y_max)], src, transformer)
            detection_features.append({"type": "Feature", "geometry": mapping(polygon),
                                       "properties": detection})
        detections_geojson = {"type": "FeatureCollection", "features": detection_features}

        west, north = transformer.transform(*(src.transform * (x0, y0)))
        east, south = transformer.transform(*(src.transform * (x1, y1)))
        roi_bounds = [[min(south, north), min(west, east)],
                      [max(south, north), max(west, east)]]

    write_json(output / "parking_occupancy.geojson", spaces_geojson)
    write_json(output / "detections.geojson", detections_geojson)
    evaluation = metrics(reference, predicted)
    write_json(output / "metrics.json", evaluation)
    with (output / "occupancy.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        columns = ["space_id", "reference_occupied", "predicted_occupied", "predicted_state",
                   "prediction_confidence", "detected_vehicle_count", "detection_ids", "is_correct"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for item in spaces:
            row = {key: item[key] for key in columns}
            row["detection_ids"] = ",".join(row["detection_ids"])
            writer.writerow(row)
    draw_overlay(view_rgb, (view_x0, view_y0), spaces, detections,
                 output / "prediction_overlay.png")
    build_map(spaces_geojson, detections_geojson, roi_rgb, roi_bounds,
              output / "occupancy_map.html")

    report = {
        "model": str(weights_path),
        "source_geotiff": str(image_path),
        "manual_reference": str(manual_path),
        "inference_scope": args.scope,
        "inference_crop_xyxy_px": [infer_x0, infer_y0, infer_x1, infer_y1],
        "visualization_crop_xyxy_px": [view_x0, view_y0, view_x1, view_y1],
        "parameters": {"imgsz": args.imgsz, "conf": args.conf, "iou": args.iou,
                       "max_det": args.max_det, "padding": args.padding,
                       "min_overlap": args.min_overlap, "device": args.device},
        "detections_total": len(detections),
        "detections_assigned_to_spaces": sum(d["assigned_space_id"] is not None for d in detections),
        "spaces_total": len(spaces),
        "reference_occupied": sum(reference),
        "predicted_occupied": sum(predicted),
        "predicted_occupancy_rate": sum(predicted) / len(predicted),
        "evaluation": evaluation,
        "outputs": {path.name: str(path) for path in expected_outputs},
        "limitations": [
            "The 24 manually labelled stalls are a development reference, not an independent final test set.",
            "Occupancy is inferred from YOLO bounding-box overlap; parking-space polygons are not detected automatically.",
            "The Songdo detector is evaluated here on a different aerial-image domain.",
        ],
    }
    write_json(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--manual", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--padding", type=int, default=64)
    parser.add_argument("--scope", choices=("full", "roi"), default="full",
                        help="Run YOLO on the full raster by default to preserve the training object scale")
    parser.add_argument("--min-overlap", type=float, default=0.2)
    parser.add_argument("--device", default="0", help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1 or not 0 <= args.min_overlap <= 1:
        parser.error("conf, iou and min-overlap must be between 0 and 1")
    if args.imgsz < 32 or args.max_det < 1 or args.padding < 0:
        parser.error("Check imgsz, max-det and padding")
    report = run(args)
    print(json.dumps({"detections": report["detections_total"],
                      "predicted_occupied": report["predicted_occupied"],
                      **report["evaluation"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
