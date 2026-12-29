"""Legacy ICEYE entry point. A single observed date can only identify water.

Supply a calibrated dB GeoTIFF and binary water reference. The three historical
commands retain their filenames to allow existing consumers to find the products.
Use run_pipeline.py --series for temporal flood change estimates.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rasterio as rio

from run_pipeline import aligned


FILES = {
    "iceye": (
        "iceye_flood_mask.tif",
        "validation_metrics.json",
        "flood_preview.png",
        "validation_report.png",
    ),
    "iceye_fixed": (
        "iceye_flood_mask_corrected.tif",
        "validation_metrics_corrected.json",
        "flood_preview_corrected.png",
        "corrected_flood_detection_report.png",
    ),
    "iceye_safe": (
        "flood_mask.tif",
        "metrics.json",
        "flood_preview.png",
        "summary_report.png",
    ),
}


def parse_args(mode="iceye"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iceye", required=True, help="Calibrated single-band ICEYE backscatter in dB"
    )
    parser.add_argument("--ref", required=True, help="Binary reference, 1 for water")
    parser.add_argument("--out", default="results_" + mode)
    parser.add_argument(
        "--threshold", type=float, default=-10.0 if mode == "iceye" else -15.0
    )
    parser.add_argument(
        "--percentile", type=float, help="Retired. Use --threshold with calibrated dB"
    )
    args = parser.parse_args()
    if args.percentile is not None:
        parser.error(
            "Percentile thresholds can force water in a dry scene. Supply --threshold in dB."
        )
    if not np.isfinite(args.threshold):
        parser.error("The threshold must be a finite dB value.")
    return args


def _scores(water, valid, labels, threshold):
    common = valid & np.isfinite(labels)
    if not common.any():
        raise ValueError("No valid overlap between ICEYE and the water reference")
    predicted = water[common]
    observed = labels[common] == 1
    tp = int((predicted & observed).sum())
    fp = int((predicted & ~observed).sum())
    fn = int((~predicted & observed).sum())
    tn = int(common.sum()) - tp - fp - fn

    def ratio(a, b):
        return a / b if b else None

    return dict(
        product="Water only, no temporal baseline",
        threshold_db=threshold,
        valid_pixels=int(valid.sum()),
        water_pixels=int(water.sum()),
        scored_pixels=int(common.sum()),
        reference_water_pixels=int(observed.sum()),
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        accuracy=ratio(tp + tn, int(common.sum())),
        f1_score=ratio(2 * tp, 2 * tp + fp + fn),
        iou=ratio(tp, tp + fp + fn),
    )


def _preview(mask, metrics, preview_path, report_path):
    step = max(1, int(np.ceil(max(mask.shape) / 1000)))
    tile = mask[::step, ::step]
    img = Image.fromarray(np.uint8(tile == 1) * 255)
    img.putalpha(Image.fromarray(np.uint8(tile != 255) * 255))
    img.save(preview_path)
    page = Image.new("RGB", (max(img.width, 450), img.height + 112), "#102335")
    page.paste(img, (0, 112), img.getchannel("A"))
    lines = [
        "ICEYE water only | white = water, black = dry, blue = no data",
        f"Threshold {metrics['threshold_db']} dB",
        f"Water pixels {metrics['water_pixels']} of {metrics['valid_pixels']}",
        f"Compared with reference on {metrics['scored_pixels']} pixels",
    ]
    for field in ("precision", "recall", "f1_score", "iou"):
        value = metrics[field]
        lines.append(field + "  " + ("undefined" if value is None else f"{value:.4f}"))
    ImageDraw.Draw(page).multiline_text(
        (8, 3), "\n".join(lines), fill="white", spacing=1
    )
    page.save(report_path)


def run_single(args, mode="iceye"):
    data, profile = aligned(args.iceye)
    valid = np.isfinite(data)
    water = valid & (data <= args.threshold)
    labels = aligned(args.ref, profile, labels=True)
    metrics = _scores(water, valid, labels, args.threshold)
    folder = Path(args.out)
    paths = [folder / p for p in FILES[mode]]
    if any(p.exists() for p in paths):
        raise FileExistsError("Choose a fresh output directory")
    folder.mkdir(parents=True, exist_ok=True)
    profile.update(
        driver="GTiff", dtype="uint8", count=1, compress="deflate", nodata=255
    )
    mask = np.where(valid, water, 255).astype("uint8")
    with rio.open(paths[0], "w", **profile) as dst:
        dst.write(mask, 1)
        dst.set_band_description(1, "Water, single observation")
    paths[1].write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    _preview(mask, metrics, paths[2], paths[3])
    return metrics


def main(mode="iceye"):
    print(json.dumps(run_single(parse_args(mode), mode), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
