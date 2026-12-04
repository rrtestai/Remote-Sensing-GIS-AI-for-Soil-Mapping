"""Step 3 - spectral indices from the Sentinel-2 composites.

Vegetation / water indices come from the all-observation median composite;
soil indices come from the bare-soil composite, where the ground is actually visible.
Every index is a reflectance ratio - an indicator, not a measurement of a soil property.
"""
from __future__ import annotations

import numpy as np

from common import C, Log, read, write, save_json

I = C.INTERIM

INFO = {
    "NDVI": ("(NIR - Red) / (NIR + Red)", "green vegetation amount and vigour",
             "cannot see the soil under a canopy; saturates in dense crops/forest"),
    "SAVI": ("1.5 (NIR - Red) / (NIR + Red + 0.5)", "vegetation where soil shows through (sparse cover)",
             "the L = 0.5 soil factor is a fixed assumption, not tuned to these soils"),
    "EVI": ("2.5 (NIR - Red) / (NIR + 6 Red - 7.5 Blue + 1)", "vegetation, less affected by haze and soil background",
            "unstable over very bright bare soil and water"),
    "BSI": ("((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue))", "bare soil vs vegetation",
            "bright built-up areas and rock score high too; says nothing about soil type"),
    "NDMI": ("(NIR - SWIR1) / (NIR + SWIR1)", "water content of vegetation / surface",
             "is NOT volumetric soil moisture; responds mainly to leaf water"),
    "NDWI": ("(Green - NIR) / (Green + NIR)", "open water (McFeeters 1996)", "turbid water and shadows are confused"),
    "CLAY": ("SWIR1 / SWIR2  (B11 / B12)", "Al-OH clay-mineral absorption near 2.2 um (higher = more clay minerals)",
             "Sentinel-2 SWIR2 is broad; moisture, organic matter and dry vegetation also change it; not a clay %"),
    "IRON": ("Red / Blue  (B04 / B02)", "ferric iron oxides (haematite/goethite) - why red soils look red",
             "illumination and dust also change it; not an Fe content"),
    "NBR2": ("(SWIR1 - SWIR2) / (SWIR1 + SWIR2)", "crop residue / dry vegetation vs bare soil",
             "used here only to pick bare-soil dates"),
    "SI": ("sqrt(Blue x Red)", "surface salinity / brightness indicator (Khan et al. 2001)",
           "only shows salt crusts on the surface; EC must be measured in the lab"),
    "BRIGHT": ("sqrt((Red^2 + Green^2 + Blue^2) / 3)", "soil surface brightness (dark Vertisols vs bright sandy/red soils)",
               "darkness is also caused by moisture and organic matter"),
}


def indices(b):
    B2, B3, B4, B8, B11, B12 = b[0], b[1], b[2], b[6], b[8], b[9]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "NDVI": (B8 - B4) / (B8 + B4),
            "SAVI": 1.5 * (B8 - B4) / (B8 + B4 + 0.5),
            "EVI": np.clip(2.5 * (B8 - B4) / (B8 + 6 * B4 - 7.5 * B2 + 1), -1, 1),
            "BSI": ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2)),
            "NDMI": (B8 - B11) / (B8 + B11),
            "NDWI": (B3 - B8) / (B3 + B8),
            "CLAY": B11 / B12,
            "IRON": B4 / B2,
            "NBR2": (B11 - B12) / (B11 + B12),
            "SI": np.sqrt(np.clip(B2 * B4, 0, None)),
            "BRIGHT": np.sqrt((B4 ** 2 + B3 ** 2 + B2 ** 2) / 3),
        }


def main():
    log = Log("03_indices")
    med = read(I / "s2_median.tif")
    bare = read(I / "s2_baresoil.tif")
    veg = indices(med)
    soil = indices(bare)
    names = list(INFO)
    write(I / "indices_median.tif", [veg[n] for n in names], names)
    write(I / "indices_baresoil.tif", [soil[n] for n in names], [n + "_bare" for n in names])
    stats = {}
    for n in names:
        src = soil if n in ("CLAY", "IRON", "SI", "BRIGHT", "BSI") else veg
        v = src[n][np.isfinite(src[n])]
        stats[n] = dict(formula=INFO[n][0], indicates=INFO[n][1], cannot=INFO[n][2],
                        composite="bare-soil" if src is soil else "median",
                        p2=float(np.percentile(v, 2)), mean=float(v.mean()), p98=float(np.percentile(v, 98)))
        log(f"  {n:6s} {stats[n]['composite']:9s} {stats[n]['p2']:7.3f} .. {stats[n]['p98']:7.3f}  mean {stats[n]['mean']:.3f}   {INFO[n][0]}")
    water = (veg["NDWI"] > 0.05) & (veg["NDVI"] < 0.1)
    log(f"  open water (NDWI > 0.05 and NDVI < 0.1): {water.mean() * 100:.2f}% of area")
    write(I / "water_mask.tif", water.astype("uint8"), ["water"], dtype="uint8", nodata=255)
    save_json(C.OUT / "logs" / "indices_stats.json", stats)
    log.done()


if __name__ == "__main__":
    main()
