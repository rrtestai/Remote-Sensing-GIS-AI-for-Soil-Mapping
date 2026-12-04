"""Step 4 - DEM and terrain analysis.

GDAL (gdalbuildvrt / gdalwarp / gdaldem) mosaics, reprojects and derives slope, aspect, hillshade, TPI.
GRASS r.watershed (run through QGIS Processing, qgis_process) computes flow accumulation and streams.
NumPy/SciPy derive curvature, Topographic Wetness Index, drainage density, terrain position and LS factor.
"""
from __future__ import annotations

import json

import numpy as np
from scipy import ndimage as ndi

from common import C, Log, grid, read, write
import gistools

I = C.INTERIM


def main():
    log = Log("04_terrain")
    g = grid()
    l, b, r, t = g["bounds"]
    tiles = sorted(str(p) for p in (C.RAW / "dem").glob("Copernicus_DSM_*.tif"))
    log(f"Copernicus DEM GLO-30 tiles: {len(tiles)}")
    vrt = I / "dem_mosaic.vrt"
    gistools.run(["gdalbuildvrt", str(vrt)] + tiles, log)
    dem = I / "dem.tif"
    gistools.run(["gdalwarp", "-overwrite", "-t_srs", C.CRS, "-tr", "30", "30", "-te", str(l), str(b), str(r), str(t),
               "-r", "bilinear", "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", str(vrt), str(dem)], log)
    for name, extra in [("slope", ["slope", "-compute_edges"]), ("aspect", ["aspect", "-compute_edges", "-zero_for_flat"]),
                        ("hillshade", ["hillshade", "-multidirectional", "-compute_edges"]),
                        ("tpi", ["TPI", "-compute_edges"]), ("roughness", ["roughness", "-compute_edges"])]:
        gistools.run(["gdaldem", extra[0], str(dem), str(I / f"{name}.tif")] + extra[1:] + ["-co", "COMPRESS=DEFLATE"], log)

    # GRASS r.watershed through QGIS Processing: D8/MFD flow accumulation + stream network
    acc, drain, stream = I / "flow_acc.tif", I / "flow_dir.tif", I / "streams.tif"
    thresh = int(1_000_000 / C.RES ** 2)   # stream starts where >= 1 km2 drains to a cell
    out = gistools.run(["qgis_process", "run", "grass:r.watershed", "--", f"elevation={dem}", f"threshold={thresh}",
                     "-s=true", "-a=true", f"accumulation={acc}", f"drainage={drain}", f"stream={stream}",
                     f"GRASS_REGION_CELLSIZE_PARAMETER={C.RES}"], log)
    log("  r.watershed (single-flow D8, -s) threshold", thresh, "cells = 1 km2")

    z = read(dem)
    slope = read(I / "slope.tif")
    a = np.abs(read(acc))
    st = read(stream)
    st = np.isfinite(st) & (st > 0)
    res = C.RES

    # curvature (Zevenbergen & Thorne 1987), 1/100 m units like ArcGIS / SAGA
    zp = np.pad(z, 1, mode="edge")
    z1, z2, z3 = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
    z4, z5, z6 = zp[1:-1, :-2], zp[1:-1, 1:-1], zp[1:-1, 2:]
    z7, z8, z9 = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]
    D = ((z4 + z6) / 2 - z5) / res ** 2
    E = ((z2 + z8) / 2 - z5) / res ** 2
    F = (-z1 + z3 + z7 - z9) / (4 * res ** 2)
    G = (-z4 + z6) / (2 * res)
    H = (z2 - z8) / (2 * res)
    gh = G ** 2 + H ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = np.where(gh > 1e-9, -2 * (D * G ** 2 + E * H ** 2 + F * G * H) / gh, 0) * 100
        plan = np.where(gh > 1e-9, 2 * (D * H ** 2 + E * G ** 2 - F * G * H) / gh, 0) * 100
    total = -2 * (D + E) * 100

    # Topographic Wetness Index  TWI = ln(a / tan b),  a = specific catchment area (m2 per m contour)
    beta = np.radians(np.maximum(slope, 0.1))
    sca = (a * res ** 2) / res
    twi = np.log(sca / np.tan(beta))

    # drainage density: stream length (km) per km2 in a 3 km moving window
    k = int(round(3000 / res)) | 1
    dd = ndi.uniform_filter(st.astype("float32"), k) * (k * k) * res / 1000 / ((k * res / 1000) ** 2)

    # terrain position (Weiss 2001): standardised TPI at 300 m and 2 km + slope
    def tpi(rad):
        kk = int(round(2 * rad / res)) | 1
        return z - ndi.uniform_filter(z, kk)
    t_small, t_large = tpi(150), tpi(1000)
    sd = lambda x: (x - np.nanmean(x)) / np.nanstd(x)  # noqa: E731
    s_small, s_large = sd(t_small), sd(t_large)
    pos = np.zeros(z.shape, "uint8")                 # landform classes (Weiss / Jenness 10-class simplified to 6)
    pos[(s_large <= -1)] = 1                         # valley / depression
    pos[(s_large > -1) & (s_large <= -0.5)] = 2      # lower slope
    pos[(np.abs(s_large) < 0.5) & (slope <= 5)] = 3  # flat / plain
    pos[(np.abs(s_large) < 0.5) & (slope > 5)] = 4   # mid slope
    pos[(s_large >= 0.5) & (s_large < 1)] = 5        # upper slope
    pos[(s_large >= 1)] = 6                          # ridge / hilltop
    pos_names = {1: "Valley", 2: "Lower slope", 3: "Flat plain", 4: "Mid slope", 5: "Upper slope", 6: "Ridge / hilltop"}

    # RUSLE LS factor (Moore & Burch 1986), slope length capped at 300 m
    As = np.minimum(sca, 300.0)
    ls = (As / 22.13) ** 0.4 * (np.sin(beta) / 0.0896) ** 1.3

    write(I / "terrain_derived.tif", [prof, plan, total, twi, dd, t_small, t_large, ls],
          ["profile_curvature", "plan_curvature", "total_curvature", "twi", "drainage_density_km_per_km2",
           "tpi_300m", "tpi_2km", "ls_factor"])
    write(I / "terrain_position.tif", pos, ["terrain_position"], dtype="uint8", nodata=0,
          tags={"classes": json.dumps(pos_names)})
    asp = read(I / "aspect.tif")
    stats = {
        "elevation_m": [float(np.nanmin(z)), float(np.nanmean(z)), float(np.nanmax(z))],
        "slope_deg": [float(np.nanmin(slope)), float(np.nanmean(slope)), float(np.nanpercentile(slope, 99))],
        "twi": [float(np.nanpercentile(twi, 1)), float(np.nanmean(twi)), float(np.nanpercentile(twi, 99))],
        "stream_km": float(st.sum() * res / 1000),
        "drainage_density_mean": float(st.sum() * res / 1000 / (z.size * res * res / 1e6)),
        "terrain_position_pct": {pos_names[k]: round(float((pos == k).mean() * 100), 1) for k in pos_names},
        "area_km2": float(z.size * res * res / 1e6),
        "grid": f"{g['width']} x {g['height']} cells at {C.RES:.0f} m",
    }
    for k, v in stats.items():
        log(f"  {k}: {v}")
    (C.OUT / "logs" / "terrain_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log.done()


if __name__ == "__main__":
    main()
