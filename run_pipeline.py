"""Time-series change mapping or explicit two-sensor water-only mode."""

import argparse
import json
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.warp import reproject, Resampling


def aligned(path, grid=None, labels=False):
    with rio.open(path) as src:
        if (
            not src.crs
            or src.transform.is_identity
            or src.transform.is_degenerate
            or not np.isfinite(tuple(src.transform)).all()
        ):
            raise ValueError(f"{path} lacks reliable georeferencing")
        if src.count != 1 or src.dtypes[0].startswith("complex"):
            raise ValueError(f"{path} must have one real-valued band")
        units = [src.units[0], src.tags(1).get("units"), src.tags().get("units")]
        if not labels and any(
            unit and unit.strip().lower() not in ("db", "decibel", "decibels")
            for unit in units
        ):
            raise ValueError(f"{path} must contain calibrated dB measurements")
        if src.scales[0] != 1 or src.offsets[0] != 0:
            raise ValueError(
                f"{path} has unapplied scale or offset. Supply physical values"
            )
        arr = src.read(1, masked=True).astype("float32").filled(np.nan)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        arr[~np.isfinite(arr)] = np.nan
        if not np.isfinite(arr).any():
            raise ValueError(f"{path} has no valid data")
        if labels and not np.isin(arr[np.isfinite(arr)], [0, 1]).all():
            raise ValueError("Reference must contain binary water labels")
        if grid is None:
            return arr, src.profile
        out = np.full((grid["height"], grid["width"]), np.nan, dtype="float32")
        reproject(
            arr,
            out,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=grid["transform"],
            dst_crs=grid["crs"],
            dst_nodata=np.nan,
            resampling=Resampling.nearest if labels else Resampling.bilinear,
        )
        if not np.any(np.isfinite(out)):
            raise ValueError("No common valid area after reprojection")
        return out


def dual_water(iceye, s1, ref, folder, ice_threshold=-13, s1_threshold=-17):
    # A single observation cannot distinguish existing water from a flood.
    if not np.isfinite([ice_threshold, s1_threshold]).all():
        raise ValueError("Water thresholds must be finite dB values")
    ice, g = aligned(iceye)
    sentinel = aligned(s1, g)
    valid = np.isfinite(ice) & np.isfinite(sentinel)
    if not valid.any():
        raise ValueError("No common footprint")
    water = ((ice <= ice_threshold) | (sentinel <= s1_threshold)) & valid
    result = dict(
        product="Water only, no temporal baseline",
        water_pixels=int(water.sum()),
        valid_pixels=int(valid.sum()),
    )
    if ref:
        labels = aligned(ref, g, True)
        mask = valid & np.isfinite(labels)
        if not mask.any() or not np.isin(labels[mask], [0, 1]).all():
            raise ValueError(
                "Reference must contain binary water labels and overlap both sensors"
            )
        tp = int((water & mask & (labels == 1)).sum())
        n = int((mask & (labels == 1)).sum())
        pred = int((mask & water).sum())
        result.update(
            precision=tp / pred if pred else None,
            recall=tp / n if n else None,
            iou=tp / (pred + n - tp) if pred + n > tp else None,
            f1=2 * tp / (n + pred) if n + pred else None,
        )
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if any((folder / f).exists() for f in ("water_mask.tif", "metrics.json")):
        raise FileExistsError("Choose a fresh output directory")
    g.update(driver="GTiff", dtype="uint8", count=1, compress="deflate", nodata=255)
    with rio.open(folder / "water_mask.tif", "w", **g) as dst:
        dst.write(np.where(valid, water, 255).astype("uint8"), 1)
    (folder / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series", type=Path, help="Folder with three aligned VV dB rasters"
    )
    parser.add_argument("--iceye", help="Calibrated ICEYE dB GeoTIFF")
    parser.add_argument("--s1", help="Calibrated Sentinel-1 VV dB GeoTIFF")
    parser.add_argument(
        "--ref", help="Optional binary water reference in two-sensor mode"
    )
    parser.add_argument("--out", default="results")
    parser.add_argument("--thr-iceye", type=float, default=-13)
    parser.add_argument("--thr-s1", type=float, default=-17)
    parser.add_argument("--change", type=float, default=3)
    args = parser.parse_args()
    if args.series and not (args.s1 or args.iceye or args.ref):
        from engine import run

        result = run(
            dict(
                op="analyze", output=args.out, threshold=args.thr_s1, change=args.change
            ),
            args.series,
        )
    elif args.iceye and args.s1 and not args.series:
        result = dual_water(
            args.iceye, args.s1, args.ref, args.out, args.thr_iceye, args.thr_s1
        )
    else:
        parser.error("Use --series or provide both --iceye and --s1 in calibrated dB.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
