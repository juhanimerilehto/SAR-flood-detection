"""Check the real Muonio replay and isolate geometric and masking failure modes."""

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin, Affine

from engine import run

DATA = Path(
    os.environ.get(
        "NEWGEN_DATA", Path(__file__).resolve().parents[2] / "datasets" / "06"
    )
)
GRID = from_origin(356000, 7546060, 10, 10)


class Synthetic(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pre = np.full((24, 24), -8, dtype=np.float32)
        self.pre[1:6, 1:6] = -22
        self.event = self.pre.copy()
        self.event[9:19, 9:19] = -23
        self.save("pre", self.pre)
        self.save("peak", self.event)
        self.save("post", self.pre)

    def save(self, name, array, crs="EPSG:32635", transform=GRID):
        with rasterio.open(
            self.root / (name + ".tif"),
            "w",
            driver="GTiff",
            width=array.shape[1],
            height=array.shape[0],
            count=1,
            dtype="float32",
            crs=crs,
            transform=transform,
            nodata=-9999,
        ) as dst:
            dst.write(array.astype(np.float32), 1)

    def test_hectare_and_export(self):
        target = self.root / "results"
        r = run({"op": "export", "output": target}, self.root)
        m = r["metrics"]
        self.assertEqual(m["new_ha"], 1)
        self.assertEqual(m["existing_ha"], 0.25)
        self.assertEqual(m["water_ha"], 1.25)
        self.assertEqual(m["remaining_ha"], 0)
        self.assertIsNone(m["iou"])
        self.assertEqual(json.loads((target / "metrics.json").read_text("utf-8")), r)
        for file, pixels in [
            ("flood_mask", 100),
            ("water_mask", 125),
            ("remaining", 0),
        ]:
            with rasterio.open(target / (file + ".tif")) as src:
                self.assertEqual(src.transform, GRID)
                self.assertEqual(src.nodata, 255)
                self.assertEqual(src.crs.to_epsg(), 32635)
                self.assertEqual(int(src.read(1, masked=True).sum()), pixels)
        with self.assertRaises(FileExistsError):
            run({"output": target}, self.root)

    def test_no_change_and_dry_control(self):
        for arr, existing in [(self.pre, 0.25), (np.full_like(self.pre, -9), 0)]:
            for name in ("pre", "peak", "post"):
                self.save(name, arr)
            m = run({}, self.root)["metrics"]
            self.assertEqual(m["existing_ha"], existing)
            self.assertEqual(m["new_ha"], 0)
            self.assertEqual(m["uncertain_ha"], 0)

    def test_nodata_in_any_date_and_preview(self):
        self.pre[11, 11] = -9999
        self.event[14, 14] = np.nan
        self.save("post", self.pre)
        self.save("peak", self.event)
        out = self.root / "output"
        r = run({"op": "preview", "output": out}, self.root)
        self.assertEqual(r["metrics"]["excluded_pixels"], 2)
        self.assertEqual(r["metrics"]["new_ha"], 0.98)
        with rasterio.open(out / "flood_mask.tif") as src:
            self.assertEqual(int(src.read_masks(1)[11, 11]), 0)
            self.assertEqual(int(src.read_masks(1)[14, 14]), 0)
        for key in ("pre", "peak", "post", "new", "remaining", "existing", "uncertain"):
            payload = r["images"][key].split(",", 1)[1]
            with Image.open(BytesIO(base64.b64decode(payload))) as img:
                self.assertEqual(img.size, (24, 24))
                self.assertEqual(img.getpixel((11, 11))[-1], 0)

    def test_reference_not_used_as_predictor(self):
        self.save("reference", np.zeros_like(self.pre))
        first = run({}, self.root)
        self.assertIs(first["is_muonio"], False)
        self.assertNotIn("Muonio EMS", " ".join(first["warnings"]))
        labels = (self.event != self.pre).astype(float)
        labels[10, 12] = -9999
        self.save("reference", labels)
        second = run({}, self.root)
        self.assertEqual(first["sensitivity"], second["sensitivity"])
        self.assertEqual(first["metrics"]["new_ha"], second["metrics"]["new_ha"])
        self.assertEqual(second["metrics"]["tp"], 99)
        self.assertEqual(second["metrics"]["f1"], 1)
        self.assertEqual(second["metrics"]["scored_ha"], 5.75)

    def test_non_db_band_tag_in_both_pipelines(self):
        from run_pipeline import aligned

        peak = self.root / "peak.tif"
        with rasterio.open(peak, "r+") as dst:
            dst.update_tags(1, units="linear")
        with self.assertRaisesRegex(ValueError, "calibrated"):
            run({}, self.root)
        with self.assertRaisesRegex(ValueError, "calibrated"):
            aligned(peak)

    def test_invalid_grids_and_values(self):
        for options in [
            dict(crs=None),
            dict(crs="EPSG:4326"),
            dict(crs="EPSG:2263"),
            dict(crs="EPSG:32634"),
            dict(transform=GRID * Affine.translation(0.1, 0)),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.save("peak", self.event, **options)
                run({}, self.root)
        for raster in [np.full_like(self.pre, -9999), self.event[:, :-1]]:
            self.save("peak", raster)
            with self.assertRaises(ValueError):
                run({}, self.root)
        for settings in [
            dict(change=-1),
            dict(threshold=float("nan")),
            dict(op="export"),
        ]:
            with self.assertRaises(ValueError):
                run(settings, self.root)

    def test_disjoint_data_and_no_fallback(self):
        a, b = self.pre.copy(), self.event.copy()
        a[:12] = -9999
        b[12:] = -9999
        self.save("pre", a)
        self.save("peak", b)
        with self.assertRaisesRegex(ValueError, "No common"):
            run({}, self.root)
        with self.assertRaises(FileNotFoundError):
            run({"path": self.root / "absent"}, DATA)

    def test_individual_dates_need_a_complete_series_or_explicit_folder(self):
        self.save("other", self.pre)
        override = self.root / "other.tif"
        for request in [
            {"peak": override},
            {"pre": self.root / "pre.tif", "peak": override, "post": ""},
        ]:
            with (
                self.subTest(request=request),
                self.assertRaisesRegex(ValueError, "pre, peak and post"),
            ):
                run(request, self.root)
        self.save("reference", np.zeros_like(self.pre))
        for request in [
            {"path": self.root, "peak": override},
            {
                "pre": self.root / "pre.tif",
                "peak": override,
                "post": self.root / "post.tif",
            },
        ]:
            result = run(request, self.root / "unavailable")
            self.assertEqual(result["metrics"]["new_ha"], 0)
            self.assertIsNone(result["metrics"]["reference_ha"])

    def test_near_threshold_and_remaining(self):
        self.event[9:19, 9:19] = -17.5
        self.save("peak", self.event)
        self.save("post", self.event)
        r = run({}, self.root)
        self.assertEqual([x["new_ha"] for x in r["sensitivity"]], [0, 1, 1])
        self.assertEqual(r["metrics"]["uncertain_ha"], 1)
        self.assertEqual(r["metrics"]["remaining_ha"], 1)
        self.assertEqual(run({"change": 10}, self.root)["metrics"]["new_ha"], 0)


@unittest.skipUnless(
    (DATA / "provenance.json").is_file(), "Muonio reference is not installed"
)
class Muonio(unittest.TestCase):
    def test_ems_replay(self):
        r = run({}, DATA)
        self.assertIs(r["is_muonio"], True)
        override = run({"path": DATA}, DATA)
        self.assertIs(override["is_muonio"], False)
        self.assertNotIn("Muonio EMS", " ".join(override["warnings"]))
        m = r["metrics"]
        self.assertEqual(r["crs"], "EPSG:32635")
        self.assertEqual(r["pixel_ha"], 0.01)
        self.assertEqual(m["valid_pixels"], 864**2)
        self.assertEqual(m["reference_ha"], 255.66)
        self.assertIn("Muonio EMS", " ".join(r["warnings"]))
        self.assertEqual(m["municipality_valid_ha"], 5203.78)
        self.assertEqual(m["municipality_reference_ha"], 137.91)
        self.assertEqual(m["new_ha"], 228.20)
        self.assertEqual(m["muonio_ha"], 132.51)
        self.assertEqual(m["remaining_ha"], 69.59)
        self.assertEqual(m["tp"] + m["fp"] + m["fn"] + m["tn"], 864**2)
        self.assertAlmostEqual(m["iou"], 11935 / (11935 + 10885 + 13631))
        self.assertAlmostEqual(m["f1"], 2 * m["iou"] / (1 + m["iou"]))
        json.dumps(r, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
