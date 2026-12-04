"""Step 7 - soil property maps (0-30 cm) at 30 m.

What is measured and what is estimated:
  * Lab-measured values exist only at WoSIS profiles (step 5) - none fall inside this study area.
  * SoilGrids 2.0 gives 250 m *model estimates* for clay, sand, silt, pH, organic carbon, nitrogen, CEC.
  * Here those estimates are downscaled to 30 m with a Random Forest on our covariates
    (area-to-point style: train at 240 m, predict at 30 m, then add back the 240 m residual so the
    30 m map still averages to SoilGrids in every block). This sharpens patterns; it does not add
    new measured information.
  * Soil moisture: OPTRAM relative surface moisture (0 = dry edge, 1 = wet edge) from Sentinel-2 SWIR,
    dry season 2025 - an index, not volumetric water content.
  * Salinity: surface salinity indicator only. EC must be measured in the lab.
  * Phosphorus and potassium: NOT mapped - no open measured data; needs Soil Health Card lab results.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from common import C, Log, read, band_names, save_json, write
from features import stack

I = C.INTERIM
R = C.OUT / "rasters"
AGG = 8   # 8 x 30 m = 240 m, close to the SoilGrids 250 m cell
PROPS = {"clay_0_30": ("Clay", "%"), "sand_0_30": ("Sand", "%"), "silt_0_30": ("Silt", "%"),
         "phh2o_0_30": ("pH (H2O)", ""), "soc_0_30": ("Organic carbon", "g/kg"), "nitrogen_0_30": ("Total nitrogen", "g/kg"),
         "cec_0_30": ("CEC", "cmol(+)/kg")}

USDA = ["Clay", "Silty clay", "Sandy clay", "Clay loam", "Silty clay loam", "Sandy clay loam", "Loam", "Silt loam",
        "Sandy loam", "Silt", "Loamy sand", "Sand"]
TEXTURE_GROUP = {"Sand": 1, "Loamy sand": 1, "Sandy loam": 1, "Loam": 2, "Silt loam": 2, "Silt": 2,
                 "Sandy clay loam": 2, "Clay loam": 2, "Silty clay loam": 2, "Sandy clay": 3, "Silty clay": 3, "Clay": 3}


def block_mean(a, k=AGG):
    H, W = a.shape[-2:]
    h, w = H // k, W // k
    a = a[..., : h * k, : w * k]
    return np.nanmean(a.reshape(a.shape[:-2] + (h, k, w, k)), axis=(-3, -1))


def usda_class(clay, sand, silt):
    """USDA soil texture triangle (Soil Survey Manual). Inputs in %, normalised to sum 100."""
    s = clay + sand + silt
    clay, sand, silt = clay / s * 100, sand / s * 100, silt / s * 100
    out = np.full(clay.shape, -1, "int16")
    conds = [
        ("Sand", (silt + 1.5 * clay) < 15),
        ("Loamy sand", ((silt + 1.5 * clay) >= 15) & ((silt + 2 * clay) < 30)),
        ("Sandy loam", ((clay >= 7) & (clay < 20) & (sand > 52) & ((silt + 2 * clay) >= 30)) |
                       ((clay < 7) & (silt < 50) & ((silt + 2 * clay) >= 30))),
        ("Loam", (clay >= 7) & (clay < 27) & (silt >= 28) & (silt < 50) & (sand <= 52)),
        ("Silt loam", ((silt >= 50) & (clay >= 12) & (clay < 27)) | ((silt >= 50) & (silt < 80) & (clay < 12))),
        ("Silt", (silt >= 80) & (clay < 12)),
        ("Sandy clay loam", (clay >= 20) & (clay < 35) & (silt < 28) & (sand > 45)),
        ("Clay loam", (clay >= 27) & (clay < 40) & (sand > 20) & (sand <= 45)),
        ("Silty clay loam", (clay >= 27) & (clay < 40) & (sand <= 20)),
        ("Sandy clay", (clay >= 35) & (sand > 45)),
        ("Silty clay", (clay >= 40) & (silt >= 40)),
        ("Clay", (clay >= 40) & (sand <= 45) & (silt < 40)),
    ]
    for name, c in conds:
        out[(out < 0) & c] = USDA.index(name)
    return out


def optram(med):
    """OPTRAM (Sadeghi et al. 2017): STR = (1 - SWIR)^2 / (2 SWIR) vs NDVI trapezoid -> 0..1."""
    red, nir, swir = med[2], med[6], med[9]
    with np.errstate(all="ignore"):
        ndvi = (nir - red) / (nir + red)
        strr = (1 - swir) ** 2 / (2 * swir)
    water = read(I / "water_mask.tif") > 0
    # water and deep shadow (SWIR2 < 0.05) are not soil and blow up STR - leave them out of the edge fit
    ok = np.isfinite(ndvi) & np.isfinite(strr) & (ndvi >= 0.2) & (ndvi < 0.8) & (swir > 0.05) & ~water
    bins = np.arange(0.2, 0.8, 0.05)
    xs, dry, wet = [], [], []
    for lo in bins:
        m = ok & (ndvi >= lo) & (ndvi < lo + 0.05)
        if m.sum() > 2000:
            v = strr[m]
            xs.append(lo + 0.025)
            dry.append(np.percentile(v, 2))
            wet.append(np.percentile(v, 98))
    di, ds = np.polyfit(xs, dry, 1)[::-1]
    wi, ws = np.polyfit(xs, wet, 1)[::-1]
    W = (strr - (di + ds * ndvi)) / ((wi + ws * ndvi) - (di + ds * ndvi))
    W = np.clip(W, 0, 1)
    W[(swir <= 0.05) | water] = np.nan
    return W, dict(dry_edge=[float(di), float(ds)], wet_edge=[float(wi), float(ws)])


def main():
    log = Log("07_properties")
    X3, names = stack()
    sg_names = band_names(I / "soilgrids_0_30.tif")
    sg = read(I / "soilgrids_0_30.tif")
    H, W = X3.shape[1:]
    Xc = block_mean(X3)                                  # covariates at 240 m
    hc, wc_ = Xc.shape[1:]
    flat = X3.reshape(len(names), -1).T
    valid = np.isfinite(flat).all(1)
    nonsoil = np.isin(read(I / "worldcover.tif"), [50, 80])
    gy, gx = np.mgrid[0:hc, 0:wc_]
    blocks = (gy // 20) * 1000 + (gx // 20)              # 4.8 km blocks for spatial CV
    out, stats = {}, {}
    for key, (label, unit) in PROPS.items():
        y = block_mean(sg[sg_names.index(key)])
        Xs = Xc.reshape(len(names), -1).T
        ys = y.ravel()
        ok = np.isfinite(Xs).all(1) & np.isfinite(ys)
        rng = np.random.default_rng(C.SEED)
        idx = rng.choice(np.flatnonzero(ok), min(25_000, ok.sum()), replace=False)
        Xt, yt, gt = Xs[idx], ys[idx], blocks.ravel()[idx]
        pred = np.zeros_like(yt)
        for tr, te in GroupKFold(5).split(Xt, yt, gt):
            m = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.4, n_jobs=-1, random_state=C.SEED)
            m.fit(Xt[tr], yt[tr])
            pred[te] = m.predict(Xt[te])
        r2 = r2_score(yt, pred)
        rmse = float(np.sqrt(np.mean((yt - pred) ** 2)))
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.4, n_jobs=-1, random_state=C.SEED).fit(Xt, yt)
        fine = np.full(flat.shape[0], np.nan, "float32")
        vi = np.flatnonzero(valid)
        for s in range(0, len(vi), 500_000):
            fine[vi[s:s + 500_000]] = m.predict(flat[vi[s:s + 500_000]])
        fine = fine.reshape(H, W)
        # residual correction so every 240 m block averages to SoilGrids
        resid = y - block_mean(fine)
        resid = np.where(np.isfinite(resid), resid, 0)
        up = ndi.zoom(resid, AGG, order=1)
        up = np.pad(up, ((0, H - up.shape[0]), (0, W - up.shape[1])), mode="edge")
        fine = fine + up
        fine[nonsoil] = np.nan
        out[key] = fine
        stats[key] = dict(label=label, unit=unit, cv_r2_240m=float(r2), cv_rmse_240m=rmse,
                          p2=float(np.nanpercentile(fine, 2)), mean=float(np.nanmean(fine)), p98=float(np.nanpercentile(fine, 98)))
        log(f"  {label:15s} spatial-CV R2 {r2:5.2f} RMSE {rmse:6.2f} {unit:10s} -> 30 m map {stats[key]['p2']:.2f}-{stats[key]['p98']:.2f} (mean {stats[key]['mean']:.2f})")
        write(R / f"prop_{key}.tif", fine, [f"{label} {unit} 0-30 cm (SoilGrids downscaled to 30 m)"])
    # uncertainty: SoilGrids 90 % prediction-interval width (0-5 cm)
    for p in ["clay", "sand", "phh2o", "soc"]:
        u = sg[sg_names.index(f"{p}_0_5_pi90")]
        write(R / f"prop_{p}_pi90_width.tif", u, [f"{p} 90% prediction interval width (SoilGrids, 0-5 cm)"])
        log(f"  uncertainty {p:6s} 90% PI width: median {np.nanmedian(u):.2f}")
    # texture
    tex = usda_class(out["clay_0_30"], out["sand_0_30"], out["silt_0_30"])
    tex[nonsoil | ~np.isfinite(out["clay_0_30"])] = -1
    grp = np.zeros(tex.shape, "uint8")
    for name, gid in TEXTURE_GROUP.items():
        grp[tex == USDA.index(name)] = gid
    write(R / "texture_usda.tif", (tex + 1).astype("uint8"), ["usda_texture_class"], dtype="uint8", nodata=0,
          tags={"classes": {i + 1: n for i, n in enumerate(USDA)}})
    write(R / "texture_group.tif", grp, ["texture_group"], dtype="uint8", nodata=0,
          tags={"classes": {1: "Sandy", 2: "Loamy", 3: "Clayey"}})
    tex_pct = {n: round(float(np.mean(tex[tex >= 0] == i) * 100), 2) for i, n in enumerate(USDA) if np.any(tex == i)}
    grp_pct = {n: round(float(np.mean(grp[grp > 0] == g) * 100), 2) for g, n in {1: "Sandy", 2: "Loamy", 3: "Clayey"}.items()}
    log(f"  USDA texture classes from SoilGrids fractions (% of soil area): {tex_pct}")
    log(f"  texture groups: {grp_pct}")
    # second texture estimate: the HWSD texture recorded for each mapped soil unit (step 6 map)
    from common import load_json
    meta = {int(k): v for k, v in load_json(I / "classes.json").items()}
    sc = read(R / "soil_class_final.tif")
    tex2 = np.zeros(sc.shape, "uint8")
    for k, v in meta.items():
        name = v["texture"].capitalize()
        if name in USDA:
            tex2[sc == k] = USDA.index(name) + 1
    write(R / "texture_from_soil_units.tif", tex2, ["usda_texture_class_from_hwsd_unit"], dtype="uint8", nodata=0,
          tags={"classes": {i + 1: n for i, n in enumerate(USDA)}})
    tex2_pct = {USDA[k - 1]: round(float(np.mean(tex2[tex2 > 0] == k) * 100), 1) for k in np.unique(tex2[tex2 > 0])}
    log(f"  USDA texture from mapped HWSD soil units (% of soil area): {tex2_pct}")
    # moisture
    med = read(I / "s2_median.tif")
    W_, edges = optram(med)
    W_[nonsoil] = np.nan
    write(R / "soil_moisture_optram.tif", W_, ["relative surface moisture 0-1 (OPTRAM, Feb-Mar 2025)"])
    log(f"  OPTRAM relative moisture: median {np.nanmedian(W_):.2f}; edges {edges}")
    # salinity indicator
    si = read(I / "indices_baresoil.tif")[band_names(I / "indices_baresoil.tif").index("SI_bare")]
    si[nonsoil] = np.nan
    write(R / "salinity_indicator_si.tif", si, ["surface salinity indicator SI = sqrt(B2*B4), bare-soil composite"])
    pi90 = {p: float(np.nanmedian(sg[sg_names.index(f"{p}_0_5_pi90")])) for p in ["clay", "sand", "phh2o", "soc"]}
    save_json(C.OUT / "logs" / "property_stats.json", dict(properties=stats, texture_pct=tex_pct, texture_group_pct=grp_pct,
                                                          texture_from_units_pct=tex2_pct, soilgrids_pi90_median=pi90,
                                                          optram_median=float(np.nanmedian(W_)),
                                                          optram=edges, not_mapped={
            "phosphorus": "no open measured data for this area - needs Soil Health Card / lab analysis",
            "potassium": "no open measured data for this area - needs Soil Health Card / lab analysis",
            "electrical_conductivity": "only a surface salinity indicator is mapped; EC must be measured (WoSIS has EC for a few Tamil Nadu profiles outside the study area)"}))
    log.done()


if __name__ == "__main__":
    main()
