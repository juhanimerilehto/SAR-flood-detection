"""Integration checks for the original sensor CLI names."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

import iceye_fixed_pipeline
import iceye_memory_safe
import iceye_pipeline
import run_pipeline


class Legacy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ice = np.full((10, 10), -5.0, dtype=np.float32)
        self.s1 = self.ice.copy()
        self.ice[1, 1] = -21
        self.ice[1, 3] = -9999
        self.s1[2, 2] = -20
        self.save("ice", self.ice)
        self.save("s1", self.s1)
        self.save("labels", (self.ice == -21).astype(np.float32), unit=None)

    def save(self, name, values, crs="EPSG:32635", unit="dB", west=356000):
        with rasterio.open(
            self.root / name,
            "w",
            driver="GTiff",
            width=10,
            height=10,
            count=1,
            dtype="float32",
            crs=crs,
            transform=from_origin(west, 7546060, 10, 10),
            nodata=-9999,
        ) as dst:
            dst.write(values, 1)
            if unit:
                dst.set_band_unit(1, unit)

    def invoke(self, script, *extra):
        folder = self.root / script.__name__
        args = [
            script.__name__,
            "--iceye",
            str(self.root / "ice"),
            "--out",
            str(folder),
            "--ref",
            str(self.root / "labels"),
            *extra,
        ]
        capture = io.StringIO()
        with (
            patch("sys.argv", args),
            contextlib.redirect_stdout(capture),
            contextlib.redirect_stderr(capture),
        ):
            script.main()
        return folder, json.loads(capture.getvalue())

    def test_dual_water_only(self):
        folder, r = self.invoke(run_pipeline, "--s1", str(self.root / "s1"))
        self.assertIn("Water only", r["product"])
        self.assertEqual((r["water_pixels"], r["valid_pixels"]), (2, 99))
        self.assertAlmostEqual(r["iou"], 0.5)
        self.assertEqual(json.loads((folder / "metrics.json").read_text()), r)
        with rasterio.open(folder / "water_mask.tif") as src:
            self.assertEqual(src.crs.to_epsg(), 32635)
            self.assertEqual(src.read(1)[1, 3], 255)
        self.assertFalse((folder / "flood_mask.tif").exists())

    def test_bad_crs_units_and_threshold(self):
        for bad in ["ice", "s1", "labels"]:
            self.save(bad, self.s1, crs=None)
            with self.assertRaisesRegex(ValueError, "georeferencing"):
                self.invoke(run_pipeline, "--s1", str(self.root / "s1"))
            self.save(bad, self.s1)
        self.save("ice", self.ice, unit="DN")
        with self.assertRaisesRegex(ValueError, "calibrated"):
            self.invoke(run_pipeline, "--s1", str(self.root / "s1"))
        with self.assertRaisesRegex(ValueError, "finite"):
            self.invoke(
                run_pipeline, "--s1", str(self.root / "s1"), "--thr-iceye", "nan"
            )

    def test_three_original_commands_and_dry_control(self):
        self.save("ice", np.full_like(self.ice, -6))
        for script, key in [
            (iceye_pipeline, "iceye"),
            (iceye_fixed_pipeline, "iceye_fixed"),
            (iceye_memory_safe, "iceye_safe"),
        ]:
            with self.subTest(script=key):
                with self.assertRaises(SystemExit):
                    self.invoke(script, "--percentile", "10")
                folder, report = self.invoke(script)
                self.assertEqual(report["water_pixels"], 0)
                self.assertIsNone(report["precision"])
                for name in iceye_pipeline.FILES[key]:
                    self.assertTrue((folder / name).is_file())

    def test_reference_disjoint_or_invalid(self):
        self.save("labels", np.zeros_like(self.ice), west=300000)
        with self.assertRaisesRegex(ValueError, "No common"):
            self.invoke(iceye_memory_safe)
        self.save("labels", np.zeros_like(self.ice), crs=None)
        with self.assertRaisesRegex(ValueError, "georeferencing"):
            self.invoke(iceye_fixed_pipeline)
        self.save("labels", self.ice)
        with self.assertRaisesRegex(ValueError, "binary"):
            self.invoke(iceye_pipeline)


if __name__ == "__main__":
    unittest.main()
