"""Validate manual pixel annotations and export reference GeoJSON and previews.

Run from the project root:
    python src/parking_monitoring/data/export_parking_annotations.py

Coordinates refer to the original raster's pixel edges (x=column, y=row).
The source affine transform is followed by reprojection to WGS84 lon/lat.
No model is run and no occupancy labels are inferred by this script.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from pyproj import Geod, Transformer
import rasterio
from rasterio.windows import Window
from shapely.geometry import Polygon, box, mapping
from shapely.geometry.polygon import orient
import yaml

ROOT = Path(__file__).resolve().parents[3]


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def polygon(item: dict, width: int, height: int) -> Polygon:
    xy = np.asarray(item["polygon_px"], dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Polygon coordinates must be finite x,y pairs")
    p = Polygon(xy)
    if not p.is_valid or p.area <= 0 or not box(0, 0, width, height).covers(p):
        raise ValueError(f"Invalid or out-of-bounds polygon: {item}")
    return p


def validate(data: dict, src: rasterio.DatasetReader, digest: str) -> dict:
    source = data["source"]
    if digest != source["sha256"]:
        raise ValueError("Source TIFF hash differs: pixel labels must not be applied to another raster")
    if (src.width, src.height) != (source["width"], source["height"]):
        raise ValueError("Source raster dimensions differ")
    if not src.crs or src.crs.to_string() != source["crs"]:
        raise ValueError("Source CRS differs or is missing")
    if not np.allclose(tuple(src.transform)[:6], source["affine_abcdef"], rtol=0, atol=1e-10):
        raise ValueError("Source affine transform differs")
    roi = box(*data["coverage"]["roi_bbox_xyxy_px"])
    if not box(0, 0, src.width, src.height).covers(roi):
        raise ValueError("ROI falls outside the raster")
    spaces, vehicles = data["spaces"], data["vehicles"]
    sp = {s["space_id"]: polygon(s, src.width, src.height) for s in spaces}
    vp = {v["vehicle_id"]: polygon(v, src.width, src.height) for v in vehicles}
    if len(sp) != len(spaces) or len(vp) != len(vehicles):
        raise ValueError("Duplicate annotation IDs")
    if any(not roi.covers(p) for p in [*sp.values(), *vp.values()]):
        raise ValueError("Annotations extend beyond their declared ROI")
    values = list(sp.values())
    for i, a in enumerate(values):
        for b in values[i + 1:]:
            if a.intersection(b).area > 1e-6:
                raise ValueError("Parking space interiors overlap")
    linked_ids = []
    for s in spaces:
        if s["occupied"] not in (0, 1) or bool(s["occupied"]) != bool(s["vehicle_ids"]):
            raise ValueError(f"Occupancy and vehicle list disagree: {s['space_id']}")
        expected = {v["vehicle_id"] for v in vehicles if v["space_id"] == s["space_id"]}
        if expected != set(s["vehicle_ids"]):
            raise ValueError("Inconsistent vehicle/space links")
        linked_ids.extend(s["vehicle_ids"])
    if Counter(linked_ids) != Counter(vp.keys()):
        raise ValueError("Every annotated vehicle must have one assigned parking space")
    shares = {}
    for v in vehicles:
        p = vp[v["vehicle_id"]]
        target = sp[v["space_id"]]
        if not target.covers(p.centroid):
            raise ValueError(f"Vehicle centre outside assigned space: {v['vehicle_id']}")
        if max(sp, key=lambda k: sp[k].intersection(p).area) != v["space_id"]:
            raise ValueError("Assigned space is not the maximum-overlap space")
        shares[v["vehicle_id"]] = round(target.intersection(p).area / p.area, 4)
        if shares[v["vehicle_id"]] < 0.5:
            raise ValueError("Most of a vehicle lies outside its assigned space")
        if not np.allclose(p.bounds, v["bbox_xyxy_px"]):
            raise ValueError("Vehicle bbox differs from its polygon bounds")
    return {"space_geometries_valid": True, "vehicle_geometries_valid": True,
            "space_interior_overlaps": 0, "vehicle_links_valid": True,
            "vehicle_fraction_in_assigned_space": shares}


def export_geojson(data: dict, src: rasterio.DatasetReader, out: Path) -> dict:
    forward = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
    backward = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    geod = Geod(ellps="WGS84")
    errors, space_areas = [], []

    def feature(points: list, properties: dict) -> dict:
        geo = []
        for x, y in points:
            lon, lat = forward.transform(*(src.transform * (x, y)))
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError("Invalid WGS84 coordinates")
            x2, y2 = ~src.transform * backward.transform(lon, lat)
            errors.append(max(abs(x2-x), abs(y2-y)))
            geo.append((lon, lat))
        p = orient(Polygon(geo), sign=1.0)
        if not p.is_valid:
            raise ValueError("Invalid reprojected polygon")
        properties["area_m2"] = round(abs(geod.geometry_area_perimeter(p)[0]), 3)
        return {"type": "Feature", "geometry": mapping(p), "properties": properties}

    common = {"image_id": data["source"]["image_id"], "annotation_id": data["annotation_id"],
              "label_source": "manual_visual", "purpose": "development_reference"}
    features = []
    for s in data["spaces"]:
        props = {**common, "space_id": s["space_id"], "reference_occupied": s["occupied"],
                 "reference_state": "occupied" if s["occupied"] else "free",
                 "vehicle_ids": s["vehicle_ids"], "pixel_vertices": s["polygon_px"]}
        f = feature(s["polygon_px"], props)
        features.append(f)
        space_areas.append(f["properties"]["area_m2"])
    write_json(out / "parking_spaces.geojson", {"type": "FeatureCollection", "features": features})
    features = [feature(v["polygon_px"], {**common, **{k: v[k] for k in
                ("vehicle_id", "space_id", "class_id", "class_name", "bbox_xyxy_px")},
                "pixel_vertices": v["polygon_px"]}) for v in data["vehicles"]]
    write_json(out / "vehicles.geojson", {"type": "FeatureCollection", "features": features})
    roi = box(*data["coverage"]["roi_bbox_xyxy_px"])
    f = feature(list(roi.exterior.coords), {**common, **data["coverage"]})
    write_json(out / "coverage.geojson", {"type": "FeatureCollection", "features": [f]})
    if max(errors) > 1e-4:
        raise ValueError("Coordinate round-trip exceeds 0.0001 pixels")
    return {"geojson_crs": "EPSG:4326", "coordinate_order": "longitude,latitude",
            "max_coordinate_roundtrip_error_px": max(errors),
            "space_area_m2_min": min(space_areas), "space_area_m2_max": max(space_areas)}


def previews(rgb: np.ndarray, data: dict, folder: Path) -> None:
    font_path = font_manager.findfont("DejaVu Sans")
    font = lambda size: ImageFont.truetype(font_path, size)
    x0, y0, x1, y1 = data["coverage"]["roi_bbox_xyxy_px"]
    scale = 4
    def render(a, b, first_row=1, last_row=12):
        image = Image.fromarray(rgb[a:b, x0:x1]).resize(((x1-x0)*scale, (b-a)*scale))
        draw = ImageDraw.Draw(image, "RGBA")
        selected = [s for s in data["spaces"] if first_row <= s["row_index_north_to_south"] <= last_row]
        selected_ids = {s["space_id"] for s in selected}
        def xy(points):
            return [((x-x0)*scale, (y-a)*scale) for x,y in points]
        for s in selected:
            colour = (240,55,65) if s["occupied"] else (20,185,90)
            points = xy(s["polygon_px"])
            draw.polygon(points, fill=(*colour, 30))
            draw.line(points + [points[0]], fill=(*colour,255), width=3)
        for v in data["vehicles"]:
            if v["space_id"] in selected_ids:
                points = xy(v["polygon_px"])
                draw.line(points + [points[0]], fill=(255,215,0,255), width=3)
        for s in selected:
            points = xy(s["polygon_px"])
            pos = (points[0][0]+9, points[0][1]+9)
            label = s["space_id"]
            bounds = draw.textbbox(pos,label,font=font(22))
            draw.rectangle((bounds[0]-3,bounds[1]-2,bounds[2]+3,bounds[3]+2),fill=(0,0,0,180))
            draw.text(pos,label,font=font(22),fill=(255,255,255,255))
        return image
    detail = render(y0,y1)
    detail.save(folder / "annotation_detail.png")

    # Three groups of four rows let every space be reviewed without a tall image.
    panels = [(700,870,1,4),(850,1015,5,8),(990,1155,9,12)]
    width, panel_height = detail.width, 700
    sheet = Image.new("RGB",(width*3, panel_height+130), "#f7f7f7")
    pen = ImageDraw.Draw(sheet)
    total = len(data["spaces"])
    occupied = sum(s["occupied"] for s in data["spaces"])
    pen.text((20,12),f"Ручная разметка: мест {total}, занятых {occupied}, свободных {total-occupied}",font=font(32),fill="#111111")
    pen.text((20,58),"Зелёный — свободно; красный — занято; жёлтый — контур автомобиля",font=font(24),fill="#333333")
    for i,(a,b,first,last) in enumerate(panels):
        panel = render(a,b,first,last)
        sheet.paste(panel,(i*width,100))
    pen.text((20,panel_height+100),"Эталон для разработки · GeoAI / giswqs; на исходнике © 2025 Google",font=font(20),fill="#333333")
    sheet.save(folder / "annotation_overview.png")

    context = Image.fromarray(rgb).resize((1313,740))
    pen = ImageDraw.Draw(context)
    sx,sy = context.width/rgb.shape[1],context.height/rgb.shape[0]
    pen.rectangle((x0*sx,y0*sy,x1*sx,y1*sy),outline="#00ffff",width=3)
    pen.text((x0*sx-100,y0*sy-28),f"Размеченный участок: мест {total}",font=font(17),fill="#00ffff",stroke_width=1,stroke_fill="black")
    context.save(folder / "source_context.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/paths.yaml"))
    parser.add_argument("--manual", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--previews", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = yaml.safe_load(resolve(root,args.config).read_text(encoding="utf-8"))["geotiff_annotations"]
    manual = resolve(root,args.manual or cfg["manual"])
    out = resolve(root,args.output or cfg["processed"])
    preview_dir = resolve(root,args.previews or cfg["previews"])
    source = resolve(root,cfg["image"])
    data = json.loads(manual.read_text(encoding="utf-8"))
    if source.resolve() != resolve(root,data["source"]["relative_path"]).resolve():
        raise ValueError("Config and manual annotation refer to different source paths")
    with source.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    with rasterio.open(source) as src:
        checks = validate(data,src,digest)
        rgb = np.moveaxis(src.read([1,2,3]),0,-1)
        out.mkdir(parents=True,exist_ok=True)
        preview_dir.mkdir(parents=True,exist_ok=True)
        checks.update(export_geojson(data,src,out))
        x0,y0,x1,y1 = data["coverage"]["roi_bbox_xyxy_px"]
        window = Window(x0,y0,x1-x0,y1-y0)
        profile = src.profile.copy()
        profile.update(width=x1-x0,height=y1-y0,count=3,transform=src.window_transform(window),
                       compress="deflate",tiled=True,blockxsize=256,blockysize=256)
        with rasterio.open(out / "reference_roi.tif","w",**profile) as dst:
            dst.write(src.read([1,2,3],window=window))
            dst.colorinterp = src.colorinterp[:3]
            dst.update_tags(annotation_id=data["annotation_id"],purpose="manual reference ROI")
    previews(rgb,data,preview_dir)
    occupied = sum(s["occupied"] for s in data["spaces"])
    report = {"annotation_id":data["annotation_id"], "source_sha256":digest,
              "spaces":len(data["spaces"]), "occupied":occupied,
              "free":len(data["spaces"])-occupied, "vehicles":len(data["vehicles"]),
              "reference_occupancy_rate":occupied/len(data["spaces"]),
              "label_source":"manual_visual; not a model prediction", "checks":checks,
              "limitations":data["annotation_rules"]}
    write_json(out / "validation_report.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
