"""The covariate stack (SCORPAN factors) used by classification and property mapping:
soil-surface spectra (S = soil itself where bare), vegetation (O), terrain (R), climate (C)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from common import C, grid, read, band_names, write

I = C.INTERIM


def chirps_mean():
    f = I / "rain_mean_annual.tif"
    if f.exists():
        return read(f)
    g = grid()
    acc = []
    for p in sorted((C.RAW / "chirps").glob("chirps-v3.0.*.tif")):
        dst = np.full((g["height"], g["width"]), np.nan, "float32")
        with rasterio.open(p) as src:
            reproject(rasterio.band(src, 1), dst, src_nodata=-9999, dst_nodata=np.nan, dst_transform=g["transform"],
                      dst_crs=g["crs"], resampling=Resampling.bilinear)
        acc.append(np.where(dst < 0, np.nan, dst))
    m = np.nanmean(acc, axis=0)
    write(f, m, ["mean_annual_rain_mm_2001_2024"])
    return m


def stack():
    """Returns (array [n_features, H, W], names)."""
    layers, names = [], []

    def add(path: Path, pick=None, prefix=""):
        a = read(path)
        a = a[None] if a.ndim == 2 else a
        nm = band_names(path)
        for i, n in enumerate(nm):
            if pick is None or n in pick:
                layers.append(a[i])
                names.append(prefix + n)

    add(I / "s2_baresoil.tif", prefix="bare_")
    add(I / "indices_median.tif", pick={"NDVI", "SAVI", "EVI", "NDMI", "NBR2"})
    add(I / "indices_baresoil.tif", pick={"BSI_bare", "CLAY_bare", "IRON_bare", "SI_bare", "BRIGHT_bare"})
    add(I / "s2_counts.tif", pick={"bare_freq_pct"})
    add(I / "landsat_median.tif", pick={"lst_c"})
    layers.append(read(I / "dem.tif")); names.append("elevation")
    layers.append(read(I / "slope.tif")); names.append("slope")
    asp = np.radians(read(I / "aspect.tif"))
    layers.append(np.sin(asp)); names.append("aspect_sin")
    layers.append(np.cos(asp)); names.append("aspect_cos")
    layers.append(read(I / "roughness.tif")); names.append("roughness")
    add(I / "terrain_derived.tif", pick={"profile_curvature", "plan_curvature", "twi", "drainage_density_km_per_km2",
                                         "tpi_300m", "tpi_2km"})
    layers.append(chirps_mean()); names.append("rain_mm")
    return np.stack(layers).astype("float32"), names


GROUP = {  # for the feature-importance chart
    "bare_": "Bare-soil spectra", "NDVI": "Vegetation", "SAVI": "Vegetation", "EVI": "Vegetation", "NDMI": "Vegetation",
    "NBR2": "Vegetation", "_bare": "Soil indices", "bare_freq": "Soil indices", "lst": "Thermal",
    "rain": "Climate",
}


def group_of(n):
    for k, v in GROUP.items():
        if n.startswith(k) or n.endswith(k) or k in n:
            if k == "bare_" and n.startswith("bare_freq"):
                return "Soil indices"
            return v
    return "Terrain"
