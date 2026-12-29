"""Aligned SAR change measurement, rendering and local GeoTIFF export."""

import base64
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from scipy import ndimage as ndi

CROSS = ndi.generate_binary_structure(2, 1)
COLORS = {
    "existing": "#3999ED",
    "new": "#2DE4D0",
    "remaining": "#FF9752",
    "uncertain": "#F4CF58",
    "municipality": "#FFFFFF",
}


def _load(path, grid, binary=False):
    if not path.is_file():
        raise FileNotFoundError(f"Missing raster: {path}")
    with rasterio.open(path) as src:
        if src.count != 1:
            raise ValueError(f"{path.name} must contain one band.")
        if not src.crs or not src.crs.is_projected:
            raise ValueError(f"{path.name} needs a projected CRS in metres.")
        if not math.isclose(src.crs.linear_units_factor[1], 1.0, rel_tol=1e-10):
            raise ValueError(f"{path.name} needs metre units.")
        t = src.transform
        if (
            t.is_identity
            or not np.isfinite(tuple(t)).all()
            or not math.isfinite(t.determinant)
            or t.determinant == 0
        ):
            raise ValueError(f"{path.name} is missing a valid affine transform.")
        current = (src.crs, t, src.shape)
        if grid is not None and current != grid:
            raise ValueError(
                f"Unaligned raster {path.name}. Match CRS, transform and shape exactly."
            )
        if src.scales[0] != 1 or src.offsets[0] != 0:
            raise ValueError(
                f"{path.name} requires scale or offset correction before use."
            )
        tags = src.tags()
        units = [src.units[0], src.tags(1).get("units"), tags.get("units")]
        if not binary and any(
            unit and unit.strip().lower() not in ("db", "decibel", "decibels")
            for unit in units
        ):
            raise ValueError(f"{path.name} must contain calibrated dB data.")
        if src.dtypes[0].startswith("complex"):
            raise ValueError(f"{path.name} must contain real measurements.")
        arr = src.read(1, masked=True)
        valid = ~np.ma.getmaskarray(arr) & np.isfinite(arr.data)
        # A GDAL sidecar mask takes priority over the nodata tag. Respect both.
        if src.nodata is not None:
            valid &= arr.data != src.nodata
        if not valid.any():
            raise ValueError(f"No valid pixels in {path.name}.")
        if binary and not np.isin(arr.data[valid], [0, 1]).all():
            raise ValueError(f"{path.name} must be a binary mask with 0 and 1.")
        values = np.where(valid, arr.data, 0).astype(bool if binary else np.float64)
        return values, valid, current, tags.get("source", "")


def _is_muonio(root, paths, sources):
    """Only attach dates and source credits to the verified example inputs."""
    manifest = root / "provenance.json"
    if not manifest.is_file() or "EMSR441 AOI02 MONIT04" not in sources.get(
        "reference", ""
    ):
        return False
    try:
        info = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if info["municipality"]["name"] != "Muonio" or "municipality" not in paths:
            return False
        if not sources["peak"].startswith("S1B_IW_GRDH_1SDV_20200609T044726"):
            return False
        for path in map(Path, paths.values()):
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != info["sha256"][path.name]
            ):
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def _png(image):
    buf = BytesIO()
    image.save(buf, format="PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _images(raw, valid, layers):
    images = {}
    alpha = (255 * valid).astype(np.uint8)
    for name, array in raw.items():
        # A fixed display range makes brightness comparable across dates.
        gray = np.uint8(np.clip((array + 26) * (255 / 26), 0, 255))
        images[name] = _png(Image.fromarray(np.dstack((gray, alpha))))
    for name, mask in layers.items():
        color = bytes.fromhex(COLORS[name][1:])
        image = Image.new("RGBA", (mask.shape[1], mask.shape[0]), (*color, 0))
        image.putalpha(Image.fromarray(np.uint8(mask & valid) * 255))
        images[name] = _png(image)
    return images


def _export(folder, report, grid, valid, layers):
    folder.mkdir(parents=True, exist_ok=False)
    crs, transform, (height, width) = grid
    report["output"] = str(folder.resolve())
    for name, mask in layers.items():
        with rasterio.open(
            folder / (name + ".tif"),
            "w",
            driver="GTiff",
            count=1,
            height=height,
            width=width,
            transform=transform,
            crs=crs,
            dtype="uint8",
            nodata=255,
            compress="deflate",
        ) as dst:
            dst.write(np.where(valid, mask, 255).astype("uint8"), 1)
            dst.set_band_description(1, name)
            dst.update_tags(
                threshold_db=report["threshold"], change_db=report["change"]
            )
    (folder / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run(a: dict, data: Path) -> dict:
    """Compare three single-band calibrated dB scenes on the same projected grid."""
    op = a.get("op", "analyze")
    if op not in ("preview", "analyze", "export"):
        raise ValueError("Choose preview, analyze or export.")
    if op == "export" and not a.get("output"):
        raise ValueError("Choose a new output directory.")
    threshold = float(a.get("threshold", -17))
    change = float(a.get("change", 3))
    if not np.isfinite([threshold, change]).all() or change < 0:
        raise ValueError("Use finite dB values and a nonnegative minimum drop.")
    dates = ("pre", "peak", "post")
    explicit = any(a.get(k) for k in dates)
    if explicit and not a.get("path") and not all(a.get(k) for k in dates):
        raise ValueError(
            "Supply pre, peak and post together or specify a path for the other dates."
        )
    root = Path(a.get("path") or data).expanduser()
    grid = None
    valid = None
    raw, paths, sources = {}, {}, {}
    for key in dates:
        path = Path(a.get(key) or root / (key + ".tif")).expanduser()
        paths[key] = str(path.resolve())
        scene, mask, current, sources[key] = _load(path, grid)
        valid = mask if grid is None else valid & mask
        grid = current
        raw[key] = scene
    if not valid.any():
        raise ValueError("No common valid pixels across the three radar scenes.")

    crs, transform, (height, width) = grid
    pixel_ha = abs(transform.determinant) / 10000
    interior = ndi.binary_erosion(valid, structure=CROSS, border_value=0)
    filtered = {}
    for key, scene in raw.items():
        median = ndi.median_filter(scene, footprint=CROSS)
        filtered[key] = np.where(interior, median, scene)
    pre, peak, post = (filtered[key] for key in ("pre", "peak", "post"))
    drop = pre - peak

    def detect(cut):
        return valid & (pre > cut) & (peak <= cut) & (drop >= change)

    def ha(mask):
        return round(float(np.count_nonzero(mask)) * pixel_ha, 10)

    existing = valid & (pre <= threshold)
    water = valid & (peak <= threshold)
    new = detect(threshold)
    remaining = new & (post <= threshold)
    uncertain = np.zeros_like(valid)
    sensitivity = []
    for cut in (threshold - 1, threshold, threshold + 1):
        variant = detect(cut)
        uncertain |= variant ^ new
        sensitivity.append(dict(threshold=cut, new_ha=ha(variant)))
    layers = dict(existing=existing, new=new, remaining=remaining, uncertain=uncertain)
    metrics = dict(
        valid_ha=ha(valid),
        valid_pixels=int(valid.sum()),
        excluded_pixels=int((~valid).sum()),
        existing_ha=ha(existing),
        water_ha=ha(water),
        new_ha=ha(new),
        remaining_ha=ha(remaining),
        uncertain_ha=ha(uncertain),
        muonio_ha=None,
        reference_ha=None,
        precision=None,
        recall=None,
        f1=None,
        iou=None,
    )
    notes = [
        "Pre-event water is a proxy for permanent water. Dark radar returns can have other causes.",
        "Uncertainty shows sensitivity to the three water thresholds. It is not a probability.",
    ]
    # Custom scenes must never pick up the example labels implicitly.
    optional = {}
    for key, filename in (
        ("reference", "reference.tif"),
        ("municipality", "muonio.tif"),
    ):
        path = Path(a.get(key) or root / filename).expanduser()
        if not a.get(key) and (explicit or not path.exists()):
            continue
        paths[key] = str(path.resolve())
        values, mask, _, sources[key] = _load(path, grid, binary=True)
        common = valid & mask
        if not common.any():
            raise ValueError(f"No valid overlap with {key}.")
        optional[key] = (values, common)

    custom = explicit or any(a.get(k) for k in ("path", "reference", "municipality"))
    is_muonio = not custom and _is_muonio(root, paths, sources)
    if "municipality" in optional:
        zone, covered = optional["municipality"]
        inside = zone & covered
        metrics.update(
            muonio_ha=ha(inside & new),
            municipality_valid_ha=ha(inside),
            municipality_remaining_ha=ha(inside & remaining),
        )
        layers["municipality"] = (
            ndi.binary_dilation(inside, structure=CROSS) & ~zone & covered
        )
        notes.append(
            "Municipal totals describe only the part of the boundary inside this crop."
        )
    if "reference" in optional:
        ref, covered = optional["reference"]
        tp = int((covered & new & ref).sum())
        fp = int((covered & new & ~ref).sum())
        fn = int((covered & ~new & ref).sum())
        tn = int(covered.sum()) - tp - fp - fn

        def ratio(x, y):
            return float(x / y) if y else None

        metrics.update(
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            reference_ha=ha(ref & covered),
            scored_ha=ha(covered),
            precision=ratio(tp, tp + fp),
            recall=ratio(tp, tp + fn),
            f1=ratio(2 * tp, 2 * tp + fp + fn),
            iou=ratio(tp, tp + fp + fn),
        )
        if "municipality" in optional:
            metrics["municipality_reference_ha"] = ha(inside & covered & ref)
        if is_muonio:
            notes.append(
                "Reference metrics measure agreement. The Muonio EMS map shares the event radar acquisition."
            )
        else:
            notes.append(
                "Reference metrics measure agreement. Verify independence and acquisition dates before interpreting them."
            )
    report = dict(
        is_muonio=is_muonio,
        width=width,
        height=height,
        crs=crs.to_string(),
        transform=list(transform)[:6],
        pixel_ha=pixel_ha,
        threshold=threshold,
        change=change,
        metrics=metrics,
        sensitivity=sensitivity,
        warnings=notes,
        inputs=paths,
        colors=COLORS,
    )
    if a.get("output"):
        _export(
            Path(a["output"]).expanduser(),
            report,
            grid,
            valid,
            dict(
                water_mask=water,
                flood_mask=new,
                existing=existing,
                remaining=remaining,
                uncertain=uncertain,
            ),
        )
    if op == "preview":
        report["images"] = _images(raw, valid, layers)
    return report
