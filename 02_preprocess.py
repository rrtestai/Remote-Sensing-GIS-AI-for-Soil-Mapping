"""Step 2 - satellite image preprocessing.

Sentinel-2 L2A (Sen2Cor surface reflectance) and Landsat 8/9 C2 L2 (LaSRC surface reflectance)
are already atmospherically corrected by ESA / USGS, so no further atmospheric correction is applied;
instead the two sensors are cross-checked against each other over the same pixels.

  1. cloud / shadow masking  (Sentinel-2 SCL classes, Landsat QA_PIXEL bits), mask dilated by 60 m
  2. reprojection of every scene (UTM 43N and 44N) onto one 30 m UTM 44N grid, clipped to the study area
  3. per-pixel median composite of all clear observations
  4. bare-soil composite: median of only the observations where the ground is bare
     (NDVI < 0.25 and NBR2 < 0.075; Demattê et al. 2018 / Rogge et al. 2018 style)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage as ndi

from common import C, Log, grid, read, write

I = C.INTERIM
S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
BARE_NDVI, BARE_NBR2 = 0.30, 0.12   # bare-soil rule (Castaldi et al. 2019 range for crop-residue-rich fields)
SCL_BAD = {0: "no data", 1: "saturated", 3: "cloud shadow", 8: "cloud medium", 9: "cloud high", 10: "thin cirrus"}


def to_grid(src_path, band, resampling):
    g = grid()
    dst = np.zeros((g["height"], g["width"]), "float32")
    with rasterio.open(src_path) as src:
        reproject(rasterio.band(src, band), dst, src_nodata=0, dst_nodata=0, dst_transform=g["transform"],
                  dst_crs=g["crs"], resampling=resampling)
    return dst


def sentinel2(log):
    scenes = pd.read_csv(C.RAW / "sentinel2" / "scenes.csv")
    goods, offs, stats = [], [], []
    for _, s in scenes.iterrows():                 # pass 1: cloud masks
        f = C.RAW / "sentinel2" / s.file
        # Processing baseline >= 04.00 adds a +1000 DN offset (BOA_ADD_OFFSET). Earth Search may already have
        # removed it, and its metadata flag is not always reliable - so test the data: clear water/dark targets
        # have blue reflectance of ~0.01-0.05, i.e. DN < 1000 if no offset is present.
        with rasterio.open(f) as src:
            blue = src.read(1, out_shape=(src.height // 8, src.width // 8)).astype("float32")
        p01 = float(np.percentile(blue[blue > 0], 0.1))
        off = -1000.0 if p01 >= 1000 else 0.0
        scl = to_grid(f, 11, Resampling.nearest)
        valid = scl > 0
        bad = np.isin(scl, [k for k in SCL_BAD if k]) & valid
        bad = ndi.binary_dilation(bad, iterations=2)    # 2 x 30 m buffer around clouds and shadows
        good = valid & ~bad
        goods.append(good)
        offs.append(off)
        pct = {v: float((scl == k).sum() / max(valid.sum(), 1) * 100) for k, v in SCL_BAD.items() if k}
        stats.append(dict(id=s.id, date=s.date, tile=s.tile, covered_pct=round(valid.mean() * 100, 1),
                          clear_pct=round(good.sum() / max(valid.sum(), 1) * 100, 1),
                          cloud_pct=round(pct["cloud medium"] + pct["cloud high"] + pct["thin cirrus"], 2),
                          shadow_pct=round(pct["cloud shadow"], 2), boa_offset=off))
        log(f"  {s.id}: covers {stats[-1]['covered_pct']:5.1f}% of grid, clear {stats[-1]['clear_pct']:5.1f}%, "
            f"cloud {stats[-1]['cloud_pct']:.2f}%, shadow {stats[-1]['shadow_pct']:.2f}%  (darkest blue DN {p01:.0f} -> offset {off:+.0f})")
    files = [C.RAW / "sentinel2" / fn for fn in scenes.file]

    def band_stack(i):                              # scenes x H x W reflectance for band i (0-based)
        out = np.stack([(to_grid(f, i + 1, Resampling.average) + o) / 10000.0 for f, o in zip(files, offs)])
        for k, gd in enumerate(goods):
            out[k][~gd] = np.nan
        return out

    n_obs = np.sum(goods, axis=0).astype("uint8")
    # bare flag per scene and pixel from red, nir, swir1, swir2
    red, nir = band_stack(2), band_stack(6)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (nir - red) / (nir + red)
    del red, nir
    sw1, sw2 = band_stack(8), band_stack(9)
    with np.errstate(invalid="ignore", divide="ignore"):
        nbr2 = (sw1 - sw2) / (sw1 + sw2)
    del sw1, sw2
    bare = (ndvi < BARE_NDVI) & (nbr2 < BARE_NBR2)
    del ndvi, nbr2
    med, bsc = [], []
    for i in range(10):                             # pass 2: per-band median and bare-soil median
        st = band_stack(i)
        with np.errstate(all="ignore"):
            med.append(np.nanmedian(st, axis=0))
            bsc.append(np.nanmedian(np.where(bare, st, np.nan), axis=0))
        del st
    med, bsc = np.stack(med), np.stack(bsc)
    log(f"  median composite from {len(files)} scenes; clear observations per pixel: "
        f"min {n_obs.min()}, median {np.median(n_obs):.0f}, max {n_obs.max()}")
    bare_n = bare.sum(0).astype("uint8")
    bare_freq = np.where(n_obs > 0, bare_n / np.maximum(n_obs, 1), np.nan).astype("float32")
    log(f"  bare-soil composite (NDVI < {BARE_NDVI} and NBR2 < {BARE_NBR2}): {np.mean(bare_n > 0) * 100:.1f}% of pixels "
        f"were bare on at least one date; mean bare frequency {np.nanmean(bare_freq):.2f}")
    # where the ground was never bare, fall back to the median (flagged by bare_obs = 0)
    bsc = np.where(np.isfinite(bsc), bsc, med)
    write(I / "s2_median.tif", med, S2_BANDS, tags={"scenes": len(files), "kind": "median of cloud-masked L2A BOA reflectance"})
    write(I / "s2_baresoil.tif", bsc, S2_BANDS, tags={"rule": f"NDVI<{BARE_NDVI} & NBR2<{BARE_NBR2}; median where never bare"})
    write(I / "s2_counts.tif", np.stack([n_obs, bare_n, bare_freq * 100]), ["clear_obs", "bare_obs", "bare_freq_pct"])
    pd.DataFrame(stats).to_csv(C.OUT / "logs" / "s2_scene_stats.csv", index=False)

    # one cloudy scene (most cloud) as the "before" picture for the video/report
    worst = int(np.argmax([s["cloud_pct"] + s["shadow_pct"] for s in stats]))
    raw_rgb = []
    f = C.RAW / "sentinel2" / scenes.iloc[worst].file
    for b in (3, 2, 1):
        raw_rgb.append((to_grid(f, b, Resampling.average) + offs[worst]) / 10000)
    scl = to_grid(f, 11, Resampling.nearest)
    write(I / "s2_before_rgb.tif", np.stack(raw_rgb + [scl]), ["B04", "B03", "B02", "SCL"],
          tags={"scene": scenes.iloc[worst].id})
    log(f"  'before' example scene: {scenes.iloc[worst].id}")


def landsat(log):
    scenes = pd.read_csv(C.RAW / "landsat" / "scenes.csv")
    stack = []
    for _, s in scenes.iterrows():
        f = C.RAW / "landsat" / s.file
        qa = to_grid(f, 8, Resampling.nearest).astype("uint16")
        # QA_PIXEL bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow
        bad = (qa == 0) | ((qa & (1 << 1 | 1 << 2 | 1 << 3 | 1 << 4 | 1 << 5)) > 0)
        bands = [to_grid(f, i, Resampling.bilinear) for i in range(1, 8)]
        sr = [np.where(b > 0, b * 0.0000275 - 0.2, np.nan) for b in bands[:6]]      # Collection-2 SR scale
        st = np.where(bands[6] > 0, bands[6] * 0.00341802 + 149.0 - 273.15, np.nan)  # surface temperature in deg C
        arr = np.stack(sr + [st])
        arr[:, bad] = np.nan
        stack.append(arr)
        log(f"  {s.id}: clear {np.isfinite(arr[0]).mean() * 100:5.1f}% of grid")
    med = np.nanmedian(np.stack(stack), axis=0)
    write(I / "landsat_median.tif", med, ["blue", "green", "red", "nir", "swir1", "swir2", "lst_c"])
    log(f"  Landsat median composite from {len(stack)} scenes; LST {np.nanpercentile(med[6], 2):.1f} - {np.nanpercentile(med[6], 98):.1f} C")

    # cross-sensor check: Sentinel-2 vs Landsat surface reflectance on identical pixels
    s2 = read(I / "s2_median.tif")
    pairs = {"red": (2, 2), "nir": (7, 3), "swir1": (8, 4), "swir2": (9, 5)}
    rng = np.random.default_rng(C.SEED)
    rows = []
    for name, (si, li) in pairs.items():
        a, b = s2[si].ravel(), med[li].ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        idx = rng.choice(np.flatnonzero(ok), min(200_000, ok.sum()), replace=False)
        slope, icpt = np.polyfit(b[idx], a[idx], 1)
        r = np.corrcoef(a[idx], b[idx])[0, 1]
        rows.append(dict(band=name, r=round(r, 3), slope=round(slope, 3), intercept=round(icpt, 4),
                         mean_s2=round(float(a[idx].mean()), 4), mean_landsat=round(float(b[idx].mean()), 4)))
        log(f"  cross-check {name:5s}: r = {r:.3f}, S2 = {slope:.3f} x Landsat {icpt:+.4f}")
    pd.DataFrame(rows).to_csv(C.OUT / "logs" / "cross_sensor_check.csv", index=False)


def main():
    log = Log("02_preprocess")
    log("Sentinel-2 L2A")
    sentinel2(log)
    log("Landsat 8/9 Collection-2 Level-2")
    landsat(log)
    log.done()


if __name__ == "__main__":
    main()
