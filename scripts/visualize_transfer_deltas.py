#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover
    Image = None
    ImageDraw = None
    ImageFont = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Create visual artifacts (CSV, GeoJSON, PNG) for top affine-vs-TPS "
            "point deltas from analyze_transfer_pair_methods JSON report."
        )
    )
    p.add_argument(
        "--report",
        default="temp/transfer_pair_report.json",
        help="Path to JSON report produced by analyze_transfer_pair_methods.py",
    )
    p.add_argument(
        "--out-csv",
        default="temp/transfer_top_deltas.csv",
        help="Output CSV path",
    )
    p.add_argument(
        "--out-geojson",
        default="temp/transfer_top_deltas.geojson",
        help="Output GeoJSON path",
    )
    p.add_argument(
        "--out-png",
        default="temp/transfer_top_deltas.png",
        help="Output PNG path",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Use only first N top deltas (0 = all in report)",
    )
    p.add_argument(
        "--no-png",
        action="store_true",
        help="Skip PNG rendering",
    )
    p.add_argument(
        "--out-overlay-png",
        default="temp/transfer_top_deltas_on_slide.png",
        help="Output PNG with red circles over target slide thumbnail",
    )
    p.add_argument(
        "--thumb-size",
        type=int,
        default=4096,
        help="Thumbnail max side for slide overlay rendering",
    )
    p.add_argument(
        "--overlay-mode",
        choices=["midpoint", "tps", "affine"],
        default="midpoint",
        help="Point position for overlay circles",
    )
    p.add_argument(
        "--overlay-all-points",
        action="store_true",
        help="Overlay all rows; default uses max one circle per guid",
    )
    p.add_argument(
        "--no-overlay",
        action="store_true",
        help="Skip slide overlay PNG rendering",
    )
    return p.parse_args()


def load_report(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise RuntimeError(f"Report file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError("Invalid report: expected JSON object")
    return data


def take_rows(report: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    rows = report.get("point_comparison", {}).get("top_point_deltas", [])
    if not isinstance(rows, list):
        raise RuntimeError("Invalid report: point_comparison.top_point_deltas must be a list")
    rows = [r for r in rows if isinstance(r, dict)]
    if limit > 0:
        rows = rows[:limit]
    if not rows:
        raise RuntimeError("No top_point_deltas in report. Re-run analyzer with larger --top-n")
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "rank",
                "guid",
                "is_nucleus",
                "seq",
                "dist",
                "dx",
                "dy",
                "x_a",
                "y_a",
                "x_b",
                "y_b",
            ]
        )
        for i, r in enumerate(rows, start=1):
            w.writerow(
                [
                    i,
                    r.get("guid"),
                    int(r.get("is_nucleus", 0)),
                    int(r.get("seq", 0)),
                    float(r.get("dist", 0.0)),
                    float(r.get("dx", 0.0)),
                    float(r.get("dy", 0.0)),
                    float(r.get("x_a", 0.0)),
                    float(r.get("y_a", 0.0)),
                    float(r.get("x_b", 0.0)),
                    float(r.get("y_b", 0.0)),
                ]
            )


def write_geojson(
    rows: list[dict[str, Any]],
    path: Path,
    *,
    method_a: str,
    method_b: str,
) -> None:
    features: list[dict[str, Any]] = []
    for i, r in enumerate(rows, start=1):
        x_a = float(r.get("x_a", 0.0))
        y_a = float(r.get("y_a", 0.0))
        x_b = float(r.get("x_b", 0.0))
        y_b = float(r.get("y_b", 0.0))
        props = {
            "rank": i,
            "guid": r.get("guid"),
            "seq": int(r.get("seq", 0)),
            "is_nucleus": int(r.get("is_nucleus", 0)),
            "dist": float(r.get("dist", 0.0)),
            "dx": float(r.get("dx", 0.0)),
            "dy": float(r.get("dy", 0.0)),
        }

        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[x_a, y_a], [x_b, y_b]],
                },
                "properties": {
                    **props,
                    "kind": "delta_vector",
                    "from_method": method_a,
                    "to_method": method_b,
                },
            }
        )

        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [x_a, y_a],
                },
                "properties": {
                    **props,
                    "kind": "point",
                    "method": method_a,
                },
            }
        )

        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [x_b, y_b],
                },
                "properties": {
                    **props,
                    "kind": "point",
                    "method": method_b,
                },
            }
        )

    out = {
        "type": "FeatureCollection",
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def _row_xy(row: dict[str, Any], mode: str) -> tuple[float, float]:
    x_a = float(row.get("x_a", 0.0))
    y_a = float(row.get("y_a", 0.0))
    x_b = float(row.get("x_b", 0.0))
    y_b = float(row.get("y_b", 0.0))

    if mode == "affine":
        return x_a, y_a
    if mode == "tps":
        return x_b, y_b
    # midpoint
    return (x_a + x_b) * 0.5, (y_a + y_b) * 0.5


def _rows_for_overlay(rows: list[dict[str, Any]], *, overlay_all_points: bool) -> list[dict[str, Any]]:
    if overlay_all_points:
        return rows

    # Keep only one (largest dist) row per guid to avoid heavy local clutter
    per_guid: dict[str, dict[str, Any]] = {}
    for row in rows:
        guid = str(row.get("guid") or "")
        dist = float(row.get("dist", 0.0))
        prev = per_guid.get(guid)
        if prev is None or dist > float(prev.get("dist", 0.0)):
            per_guid[guid] = row
    out = list(per_guid.values())
    out.sort(key=lambda r: float(r.get("dist", 0.0)), reverse=True)
    return out


def _load_target_thumbnail(
    target_slide_path: Path,
    *,
    thumb_size: int,
) -> tuple["Image.Image", int, int]:
    if Image is None:
        raise RuntimeError("Pillow is not available; cannot render overlay")

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from wsi_align_and_analyse.logic.thumbnail_loader import ThumbnailLoader
    from wsi_align_and_analyse.wsi.importer import WSIImporter

    importer = WSIImporter(target_slide_path)
    level_dims = importer.level_dimensions
    if not level_dims:
        raise RuntimeError(f"Cannot read full-res dimensions for slide: {target_slide_path}")
    full_w, full_h = level_dims[0]

    arr = ThumbnailLoader.get(target_slide_path, size=int(max(64, thumb_size)))
    img = Image.fromarray(arr).convert("RGBA")
    return img, int(full_w), int(full_h)


def _color_scale(value: float, vmin: float, vmax: float) -> tuple[int, int, int]:
    if vmax <= vmin:
        return (220, 30, 30)
    t = (value - vmin) / (vmax - vmin)
    t = max(0.0, min(1.0, t))
    # green -> yellow -> red
    if t < 0.5:
        k = t / 0.5
        r = int(60 + (255 - 60) * k)
        g = int(180 + (220 - 180) * k)
        b = int(60 * (1 - k))
    else:
        k = (t - 0.5) / 0.5
        r = 255
        g = int(220 * (1 - k))
        b = int(20 * (1 - k))
    return (r, g, b)


def write_png(
    rows: list[dict[str, Any]],
    path: Path,
    *,
    method_a: str,
    method_b: str,
) -> None:
    draw_mod = ImageDraw
    font_mod = ImageFont
    if Image is None or draw_mod is None or font_mod is None:
        raise RuntimeError("Pillow is not available; cannot render PNG")

    xs = []
    ys = []
    dists = []
    for r in rows:
        xs.extend([float(r.get("x_a", 0.0)), float(r.get("x_b", 0.0))])
        ys.extend([float(r.get("y_a", 0.0)), float(r.get("y_b", 0.0))])
        dists.append(float(r.get("dist", 0.0)))

    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    dx = max(max_x - min_x, 1.0)
    dy = max(max_y - min_y, 1.0)

    width = 1800
    height = 1400
    margin = 80

    img = Image.new("RGB", (width, height), (250, 250, 252))
    draw = draw_mod.Draw(img)
    font = font_mod.load_default()

    plot_w = width - 2 * margin
    plot_h = height - 2 * margin

    def to_px(x: float, y: float) -> tuple[int, int]:
        tx = (x - min_x) / dx
        ty = (y - min_y) / dy
        px = int(margin + tx * plot_w)
        py = int(height - margin - ty * plot_h)
        return px, py

    # Frame
    draw.rectangle([margin, margin, width - margin, height - margin], outline=(90, 90, 90), width=2)

    vmin = min(dists)
    vmax = max(dists)

    # Draw vectors and points
    for i, r in enumerate(rows, start=1):
        x_a = float(r.get("x_a", 0.0))
        y_a = float(r.get("y_a", 0.0))
        x_b = float(r.get("x_b", 0.0))
        y_b = float(r.get("y_b", 0.0))
        dist = float(r.get("dist", 0.0))

        p0 = to_px(x_a, y_a)
        p1 = to_px(x_b, y_b)
        color = _color_scale(dist, vmin, vmax)

        draw.line([p0, p1], fill=color, width=3)
        draw.ellipse([p0[0] - 3, p0[1] - 3, p0[0] + 3, p0[1] + 3], fill=(40, 90, 200), outline=(20, 50, 120))
        draw.ellipse([p1[0] - 3, p1[1] - 3, p1[0] + 3, p1[1] + 3], fill=(220, 40, 40), outline=(120, 20, 20))

        if i <= 30:
            draw.text((p1[0] + 5, p1[1] - 4), str(i), fill=(20, 20, 20), font=font)

    title = f"Top transfer deltas: {method_a} -> {method_b}"
    subtitle = f"N={len(rows)} | min={vmin:.2f}px mean~(top)={sum(dists)/len(dists):.2f}px max={vmax:.2f}px"
    draw.text((margin, 20), title, fill=(20, 20, 20), font=font)
    draw.text((margin, 40), subtitle, fill=(60, 60, 60), font=font)

    legend_y = height - 45
    for i in range(0, 200):
        t = i / 199.0
        d = vmin + t * (vmax - vmin)
        c = _color_scale(d, vmin, vmax)
        draw.line([(margin + i, legend_y), (margin + i, legend_y + 12)], fill=c, width=1)
    draw.text((margin, legend_y + 14), f"low {vmin:.1f}px", fill=(50, 50, 50), font=font)
    draw.text((margin + 130, legend_y + 14), f"high {vmax:.1f}px", fill=(50, 50, 50), font=font)
    draw.text((width - 380, height - 30), f"Blue={method_a}, Red={method_b}", fill=(50, 50, 50), font=font)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def write_overlay_png(
    report: dict[str, Any],
    rows: list[dict[str, Any]],
    path: Path,
    *,
    method_a: str,
    method_b: str,
    thumb_size: int,
    overlay_mode: str,
    overlay_all_points: bool,
) -> int:
    draw_mod = ImageDraw
    font_mod = ImageFont
    if Image is None or draw_mod is None or font_mod is None:
        raise RuntimeError("Pillow is not available; cannot render PNG")

    pair = report.get("pair") or {}
    target_slide = Path(str(pair.get("target_path") or "")).expanduser()
    if not target_slide.exists():
        raise RuntimeError(f"Target slide not found for overlay: {target_slide}")

    overlay_rows = _rows_for_overlay(rows, overlay_all_points=overlay_all_points)
    if not overlay_rows:
        raise RuntimeError("No rows available for overlay")

    img, full_w, full_h = _load_target_thumbnail(target_slide, thumb_size=thumb_size)
    draw = draw_mod.Draw(img, "RGBA")
    font = font_mod.load_default()

    thumb_w, thumb_h = img.size
    sx = thumb_w / max(float(full_w), 1.0)
    sy = thumb_h / max(float(full_h), 1.0)

    dists = [float(r.get("dist", 0.0)) for r in overlay_rows]
    vmin = min(dists)
    vmax = max(dists)
    vrng = max(vmax - vmin, 1e-6)

    for i, row in enumerate(overlay_rows, start=1):
        x, y = _row_xy(row, overlay_mode)
        dist = float(row.get("dist", 0.0))
        px = x * sx
        py = y * sy

        t = (dist - vmin) / vrng
        radius = int(round(6 + 24 * t))
        alpha = int(round(80 + 140 * t))
        color = (255, 30, 30, alpha)
        outline = (150, 0, 0, min(255, alpha + 40))

        bbox = [px - radius, py - radius, px + radius, py + radius]
        draw.ellipse(bbox, outline=outline, width=2, fill=color)

        if i <= 40:
            draw.text((px + radius + 3, py - 6), f"{i}", fill=(20, 20, 20, 255), font=font)

    pad = 8
    title = f"Top deltas ({method_a} -> {method_b}) on target slide"
    mode_desc = {
        "midpoint": "circle center = midpoint between methods",
        "tps": "circle center = TPS coordinate",
        "affine": "circle center = affine coordinate",
    }[overlay_mode]
    subtitle = (
        f"rows={len(overlay_rows)} | min={vmin:.1f}px max={vmax:.1f}px | {mode_desc}"
    )

    text_bg = (255, 255, 255, 180)
    draw.rectangle([10, 10, 10 + 980, 62], fill=text_bg)
    draw.text((10 + pad, 10 + pad), title, fill=(10, 10, 10, 255), font=font)
    draw.text((10 + pad, 10 + pad + 18), subtitle, fill=(30, 30, 30, 255), font=font)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path)
    return len(overlay_rows)


def main() -> None:
    args = parse_args()
    report_path = Path(args.report)
    report = load_report(report_path)
    rows = take_rows(report, args.limit)

    method_a = str(report.get("method_a", "method_a"))
    method_b = str(report.get("method_b", "method_b"))

    csv_path = Path(args.out_csv)
    geojson_path = Path(args.out_geojson)
    png_path = Path(args.out_png)
    overlay_png_path = Path(args.out_overlay_png)

    write_csv(rows, csv_path)
    write_geojson(rows, geojson_path, method_a=method_a, method_b=method_b)

    rendered_png = False
    if not args.no_png:
        write_png(rows, png_path, method_a=method_a, method_b=method_b)
        rendered_png = True

    rendered_overlay = False
    overlay_rows_count = 0
    if not args.no_overlay:
        overlay_rows_count = write_overlay_png(
            report,
            rows,
            overlay_png_path,
            method_a=method_a,
            method_b=method_b,
            thumb_size=args.thumb_size,
            overlay_mode=args.overlay_mode,
            overlay_all_points=bool(args.overlay_all_points),
        )
        rendered_overlay = True

    print(f"Loaded report: {report_path}")
    print(f"Rows used: {len(rows)}")
    print(f"CSV: {csv_path}")
    print(f"GeoJSON: {geojson_path}")
    if rendered_png:
        print(f"PNG: {png_path}")
    else:
        print("PNG: skipped")
    if rendered_overlay:
        print(f"Overlay PNG: {overlay_png_path} (rows plotted: {overlay_rows_count})")
    else:
        print("Overlay PNG: skipped")


if __name__ == "__main__":
    main()
