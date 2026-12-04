"""Step 5 - soil reference data preparation.

  * HWSD v2 soil mapping units (1 km legacy soil map, FAO/IIASA)  -> soil-group labels
  * stratified training/validation points drawn inside those units, away from unit boundaries
  * SoilGrids 2.0 (250 m ISRIC predictions) -> 0-30 cm averages in real units, on the 30 m grid
  * WoSIS measured profiles -> topsoil (0-30 cm) lab values, and an independent check of SoilGrids
  * ESA WorldCover 2021 -> water / built-up masks

Important: HWSD units and SoilGrids values are themselves maps (legacy survey / model), not field
measurements. Only WoSIS values are laboratory measurements.
"""
from __future__ import annotations

import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.warp import reproject
from scipy import ndimage as ndi
from shapely.geometry import Point, shape

from common import C, UA, Log, grid, read, write, save_json

I = C.INTERIM
V = C.OUT / "vectors"

# HWSD SMU -> class used in this project (dominant soil + HWSD texture)
HWSD_TEXTURE = {1: "heavy clay", 2: "silty clay", 3: "clay", 4: "silty clay loam", 5: "clay loam", 6: "silt",
                7: "silt loam", 8: "sandy clay", 9: "loam", 10: "sandy clay loam", 11: "sandy loam",
                12: "loamy sand", 13: "sand"}
SG_SCALE = {"clay": (10, "%"), "sand": (10, "%"), "silt": (10, "%"), "phh2o": (10, "pH"), "soc": (10, "g/kg"),
            "nitrogen": (100, "g/kg"), "cec": (10, "cmol(+)/kg"), "bdod": (100, "g/cm3")}


def to_grid_file(path, resampling, band=1, src_nodata=None):
    g = grid()
    dst = np.full((g["height"], g["width"]), np.nan, "float32")
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, band), dst, src_nodata=src_nodata if src_nodata is not None else src.nodata,
                  dst_nodata=np.nan, dst_transform=g["transform"], dst_crs=g["crs"], resampling=resampling)
    return dst


def hwsd_labels(log):
    smu = pd.read_csv(C.RAW / "hwsd2" / "hwsd2_smu_aoi.csv").set_index("HWSD2_SMU_ID")
    lab = to_grid_file(C.RAW / "hwsd2" / "hwsd2_smu_aoi.tif", Resampling.nearest)
    classes = {}
    for k in sorted(int(v) for v in np.unique(lab[np.isfinite(lab)])):
        wrb2 = smu.loc[k, "WRB2"]
        if wrb2 not in C.WRB_TO_GROUP:
            log(f"  SMU {k} ({wrb2}) is not a soil (water/urban) - excluded")
            continue
        tex = HWSD_TEXTURE.get(int(smu.loc[k, "TEXTURE_USDA"]) if pd.notna(smu.loc[k, "TEXTURE_USDA"]) else 0, "?")
        group = C.WRB_TO_GROUP[wrb2]
        upland = str(smu.loc[k, "KOPPEN"]) == "C"
        name = f"{group.split(' (')[0]} - {tex}{', uplands' if upland else ''}"
        classes[k] = dict(name=name, wrb=smu.loc[k, "WRB4"], group=group, texture=tex,
                          drainage=smu.loc[k, "DRAINAGE"], koppen=smu.loc[k, "KOPPEN"])
    order = sorted(classes, key=lambda k: -np.sum(lab == k))
    cls = np.zeros(lab.shape, "uint8")
    meta = {}
    for i, k in enumerate(order, 1):
        cls[lab == k] = i
        meta[i] = dict(classes[k], hwsd_smu=k, area_km2=round(float((lab == k).sum() * C.RES ** 2 / 1e6), 1))
        log(f"  class {i}: {meta[i]['name']:42s} WRB {meta[i]['wrb']:5s} SMU {k}  {meta[i]['area_km2']:7.1f} km2")
    return cls, meta


def masks(log):
    wc = None
    for f in sorted((C.RAW / "worldcover").glob("*.tif")):
        a = to_grid_file(f, Resampling.mode, src_nodata=0)
        wc = a if wc is None else np.where(np.isfinite(a), a, wc)
    names = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up", 60: "Bare / sparse",
             80: "Water", 90: "Herbaceous wetland"}
    for k, n in names.items():
        log(f"  WorldCover {n:18s} {np.mean(wc == k) * 100:5.1f}%")
    write(I / "worldcover.tif", np.nan_to_num(wc).astype("uint8"), ["worldcover_2021"], dtype="uint8", nodata=0)
    nonsoil = np.isin(wc, [50, 80])
    return wc, nonsoil


def soilgrids(log):
    out, names = [], []
    w = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}
    for p in C.SOILGRIDS_PROPS:
        acc = 0
        for d, wt in w.items():
            a = to_grid_file(C.RAW / "soilgrids" / f"{p}_{d}_mean.tif", Resampling.bilinear, src_nodata=0)
            acc = acc + a * wt
        v = acc / sum(w.values()) / SG_SCALE[p][0]
        out.append(v)
        names.append(f"{p}_0_30")
        log(f"  SoilGrids {p:8s} 0-30 cm: {np.nanpercentile(v, 2):7.2f} - {np.nanpercentile(v, 98):7.2f} {SG_SCALE[p][1]}")
    for p in ["clay", "sand", "phh2o", "soc"]:
        lo = to_grid_file(C.RAW / "soilgrids" / f"{p}_0-5cm_Q0.05.tif", Resampling.bilinear, src_nodata=0)
        hi = to_grid_file(C.RAW / "soilgrids" / f"{p}_0-5cm_Q0.95.tif", Resampling.bilinear, src_nodata=0)
        out.append((hi - lo) / SG_SCALE[p][0])
        names.append(f"{p}_0_5_pi90")
    write(I / "soilgrids_0_30.tif", out, names, tags={"source": "ISRIC SoilGrids 2.0 (250 m), bilinear to 30 m"})
    return dict(zip(names, out))


def sample_points(cls, nonsoil, meta, log, n_per_class=700, edge_m=1500):
    """Stratified random points inside each HWSD unit, at least edge_m from a unit boundary."""
    g = grid()
    rng = np.random.default_rng(C.SEED)
    rows = []
    for k in meta:
        inside = ndi.binary_erosion(cls == k, iterations=int(edge_m / C.RES)) & ~nonsoil
        idx = np.flatnonzero(inside)
        take = rng.choice(idx, min(n_per_class, len(idx)), replace=False)
        r, c = np.unravel_index(take, cls.shape)
        x, y = rasterio.transform.xy(g["transform"], r, c)
        for xi, yi, ri, ci in zip(x, y, r, c):
            rows.append(dict(cls=k, cls_name=meta[k]["name"], row=int(ri), col=int(ci), geometry=Point(xi, yi)))
        log(f"  class {k}: {len(take)} sample points (eligible core area {len(idx) * C.RES ** 2 / 1e6:.0f} km2)")
    pts = gpd.GeoDataFrame(rows, crs=C.CRS)
    # 5 km spatial blocks, used for spatial cross-validation in step 6
    pts["block"] = ((pts.geometry.x // 5000).astype(int).astype(str) + "_" + (pts.geometry.y // 5000).astype(int).astype(str))
    return pts


def wosis(log, sg):
    prof = pd.read_csv(C.RAW / "wosis" / "profiles.csv")
    lay = pd.read_csv(C.RAW / "wosis" / "layers.csv")
    lay = lay[(lay.upper_depth < 30) & lay.value_avg.notna()].copy()
    lay["top"] = lay.upper_depth.clip(0, 30)
    lay["bot"] = lay.lower_depth.clip(0, 30)
    lay["w"] = (lay.bot - lay.top).clip(lower=0.01)
    top = (lay.assign(vw=lay.value_avg * lay.w).groupby(["profile_id", "property"])[["vw", "w"]].sum())
    top = (top.vw / top.w).unstack()
    prof = prof.set_index("profile_id").join(top, how="inner")
    gdf = gpd.GeoDataFrame(prof, geometry=[Point(xy) for xy in zip(prof.longitude, prof.latitude)], crs="EPSG:4326")
    g = grid()
    l, b, r, t = g["bounds"]
    in_aoi = gdf.to_crs(C.CRS).geometry.apply(lambda p: l <= p.x <= r and b <= p.y <= t)
    gdf["in_study_area"] = in_aoi.values
    log(f"  WoSIS profiles with topsoil data: {len(gdf)} in the Tamil Nadu box, {int(in_aoi.sum())} inside the study area")

    # SoilGrids value at each measured profile (REST point query; ISRIC fair-use = max 5 calls/min)
    cache = C.RAW / "wosis" / "soilgrids_at_profiles.csv"
    done = pd.read_csv(cache).set_index("profile_id") if cache.exists() else pd.DataFrame()
    rows = []
    for pid, rec in gdf.iterrows():
        if len(done) and pid in done.index:
            rows.append(done.loc[pid].to_dict() | {"profile_id": pid})
            continue
        u = ("https://rest.isric.org/soilgrids/v2.0/properties/query?"
             f"lon={rec.longitude}&lat={rec.latitude}&property=clay&property=sand&property=silt&property=phh2o"
             "&property=soc&depth=0-5cm&depth=5-15cm&depth=15-30cm&value=mean")
        r = None
        for attempt in range(6):
            try:
                r = requests.get(u, headers=UA, timeout=120)
                if r.status_code == 200:
                    break
            except requests.RequestException as ex:
                log(f"    profile {pid}: {type(ex).__name__}, retrying")
            time.sleep(30)
        if r is None or r.status_code != 200:
            log(f"    profile {pid}: SoilGrids not reachable - skipped")
            continue
        row = {"profile_id": pid}
        for layer in r.json()["properties"]["layers"]:
            vals = [d["values"]["mean"] for d in layer["depths"]]
            if None in vals:
                continue
            v = (vals[0] * 5 + vals[1] * 10 + vals[2] * 15) / 30 / layer["unit_measure"]["d_factor"]
            row["sg_" + layer["name"]] = v
        rows.append(row)
        pd.DataFrame(rows).to_csv(cache, index=False)
        time.sleep(13)
    sgp = pd.DataFrame(rows).set_index("profile_id")
    gdf = gdf.join(sgp)
    pairs = {"phaq": "sg_phh2o", "orgc": "sg_soc", "clay": "sg_clay", "sand": "sg_sand", "silt": "sg_silt"}
    val = {}
    for m, s in pairs.items():
        if m not in gdf or s not in gdf:
            continue
        for subset, sel in (("all", np.ones(len(gdf), bool)),
                            ("located ~100 m", (gdf.positional_uncertainty == "Circa 100 m").values)):
            d = gdf[sel][[m, s]].dropna()
            if len(d) < 4:
                continue
            e = d[s] - d[m]
            val[f"{m}|{subset}"] = dict(n=len(d), r=float(np.corrcoef(d[m], d[s])[0, 1]), rmse=float(np.sqrt((e ** 2).mean())),
                                        bias=float(e.mean()), mean_measured=float(d[m].mean()))
            log(f"  SoilGrids vs measured {m:5s} ({subset:14s}) n={len(d):3d}  r={val[f'{m}|{subset}']['r']:.2f}  "
                f"RMSE={val[f'{m}|{subset}']['rmse']:.2f}  bias={val[f'{m}|{subset}']['bias']:+.2f}")
    keep = [c for c in ["profile_code", "dataset_code", "year", "positional_uncertainty", "in_study_area", "phaq", "orgc",
                        "clay", "sand", "silt", "elco20", "elcosp", "nitkjd", "cecph7"] + list(pairs.values()) if c in gdf]
    gdf[keep + ["geometry"]].to_file(V / "wosis_profiles_tamilnadu.gpkg", layer="wosis_topsoil_0_30cm", driver="GPKG")
    save_json(C.OUT / "logs" / "soilgrids_vs_wosis.json", val)
    return gdf


def main():
    import sys
    if sys.argv[1:] == ["wosis"]:
        log = Log("05_reference_wosis")
        wosis(log, None)
        log.done()
        return
    log = Log("05_reference")
    log("HWSD v2 soil mapping units -> classes")
    cls, meta = hwsd_labels(log)
    log("ESA WorldCover 2021 masks")
    wc, nonsoil = masks(log)
    write(I / "reference_classes.tif", cls, ["hwsd_class"], dtype="uint8", nodata=0)
    save_json(I / "classes.json", meta)
    # vector version of the HWSD units
    g = grid()
    polys = [dict(cls=int(v), name=meta[int(v)]["name"], geometry=shape(s))
             for s, v in shapes(cls, mask=cls > 0, transform=g["transform"])]
    gpd.GeoDataFrame(polys, crs=C.CRS).dissolve("cls", as_index=False).to_file(
        V / "reference.gpkg", layer="hwsd2_soil_units", driver="GPKG")
    log("SoilGrids 2.0")
    sg = soilgrids(log)
    log("Training / validation points")
    pts = sample_points(cls, nonsoil, meta, log)
    pts.to_file(V / "reference.gpkg", layer="training_points", driver="GPKG")
    log(f"  {len(pts)} points in {pts.block.nunique()} spatial blocks of 5 km")
    log("WoSIS measured profiles")
    wosis(log, sg)
    log.done()


if __name__ == "__main__":
    main()
