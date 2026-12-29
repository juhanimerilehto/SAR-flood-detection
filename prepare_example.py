"""Generate three fictional, co-registered dB arrays to exercise the change workflow."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


def main():
    folder = Path(__file__).resolve().parent / ".example-data"
    folder.mkdir(exist_ok=False)
    y, x = np.indices((384, 384))
    centre = 186 + 36 * np.sin(y / 38) + 20 * np.sin(y / 22)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 1.9, size=x.shape)
    for name, radius in [("pre", 9), ("peak", 33), ("post", 15)]:
        wet = np.abs(x - centre) < radius * (1 + 0.3 * np.sin(y / 17))
        db = np.where(wet, -20.0, -11.0) + noise + rng.normal(0, 0.8, size=x.shape)
        path = folder / (name + ".tif")
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=x.shape[1],
            height=x.shape[0],
            count=1,
            dtype="float32",
            transform=from_origin(400000, 7000000, 10, 10),
            crs="EPSG:3067",
            nodata=-9999,
            compress="deflate",
        ) as dst:
            dst.write(db.astype("float32"), 1)
            dst.set_band_unit(1, "dB")
            dst.update_tags(source="Synthetic example only")
    print("Created three synthetic rasters in", folder)


if __name__ == "__main__":
    main()
