"""Step 8 - soil erosion susceptibility (RUSLE) and land suitability screening.

RUSLE  A = R x K x LS x C x P   (t/ha/yr; a susceptibility estimate, not measured soil loss)
  R  rainfall erosivity    R = 79 + 0.363 P  (Singh et al. 1981, India; P = CHIRPS mean annual rain, mm) - SI units MJ mm/ha/h/yr
  K  soil erodibility      Williams (1995) EPIC equation from sand, silt, clay, organic carbon (step 7)
  LS slope length/steep.   Moore & Burch (1986) from flow accumulation and slope (step 4)
  C  cover management      C = exp(-2 NDVI / (1 - NDVI))  (Van der Knijff et al. 2000), dry-season NDVI
  P  support practice      1 (no terracing data available)

Land suitability for rainfed field crops: FAO (1976) limiting-factor approach, screening level.
"""
from __future__ import annotations

import numpy as np

from common import C, Log, read, band_names, save_json, write
from features import chirps_mean

I = C.INTERIM
R = C.OUT / "rasters"

EROSION_CLASSES = [(0, 5, "Very low"), (5, 10, "Low"), (10, 20, "Moderate"), (20, 40, "High"), (40, 1e9, "Very high")]

# suitability thresholds: (S1 limit, S2 limit, S3 limit) - beyond S3 = N (not suitable)
SUIT = {
    "slope_deg": (3, 8, 15),
    "erosion_t_ha": (10, 20, 40),
    "ph_low": (6.0, 5.5, 5.0),   # lower is worse
    "ph_high": (7.5, 8.0, 8.5),
    "soc_g_kg": (10, 6, 3),      # lower is worse
    "twi": (11, 13, 15),         # very high = waterlogging risk
}


def k_factor(sand, silt, clay, soc_g_kg):
    """Williams (1995) EPIC K (t ha h / ha MJ mm). Inputs %, %, %, g/kg organic carbon."""
    oc = soc_g_kg / 10.0  # %
    sn1 = 1 - sand / 100
    fcsand = 0.2 + 0.3 * np.exp(-0.256 * sand * (1 - silt / 100))
    fcl_si = (silt / (clay + silt)) ** 0.3
    forgc = 1 - 0.25 * oc / (oc + np.exp(3.72 - 2.95 * oc))
    fhisand = 1 - 0.7 * sn1 / (sn1 + np.exp(-5.51 + 22.9 * sn1))
    return 0.1317 * fcsand * fcl_si * forgc * fhisand


def main():
    log = Log("08_erosion_suitability")
    nonsoil = np.isin(read(I / "worldcover.tif"), [50, 80])
    rain = chirps_mean()
    Rf = 79 + 0.363 * rain
    sand, silt, clay = (read(R / f"prop_{p}_0_30.tif") for p in ("sand", "silt", "clay"))
    soc = read(R / "prop_soc_0_30.tif")
    K = k_factor(sand, silt, clay, soc)
    td = read(I / "terrain_derived.tif")
    tn = band_names(I / "terrain_derived.tif")
    LS = td[tn.index("ls_factor")]
    twi = td[tn.index("twi")]
    ndvi = read(I / "indices_median.tif")[band_names(I / "indices_median.tif").index("NDVI")]
    Cf = np.clip(np.exp(-2 * ndvi / (1 - np.clip(ndvi, None, 0.95))), 0, 1)
    A = Rf * K * LS * Cf * 1.0
    A[nonsoil] = np.nan
    cls = np.zeros(A.shape, "uint8")
    for i, (lo, hi, _) in enumerate(EROSION_CLASSES, 1):
        cls[(A >= lo) & (A < hi)] = i
    write(R / "erosion_rusle_t_ha_yr.tif", A, ["RUSLE soil loss susceptibility t/ha/yr"])
    write(R / "erosion_factors.tif", [Rf, K, LS, Cf], ["R_erosivity", "K_erodibility", "LS", "C_cover"])
    write(R / "erosion_class.tif", cls, ["erosion_class"], dtype="uint8", nodata=0,
          tags={"classes": {i: n for i, (_, _, n) in enumerate(EROSION_CLASSES, 1)}})
    pct = {n: round(float(np.mean(cls[cls > 0] == i) * 100), 1) for i, (_, _, n) in enumerate(EROSION_CLASSES, 1)}
    log(f"  R  {np.nanmin(Rf):.0f}-{np.nanmax(Rf):.0f}   K {np.nanpercentile(K, 2):.4f}-{np.nanpercentile(K, 98):.4f}   "
        f"LS median {np.nanmedian(LS):.2f} (p99 {np.nanpercentile(LS, 99):.1f})   C median {np.nanmedian(Cf):.3f}")
    log(f"  RUSLE A: median {np.nanmedian(A):.2f}, mean {np.nanmean(A):.2f}, p95 {np.nanpercentile(A, 95):.1f} t/ha/yr")
    log(f"  erosion classes (% of soil area): {pct}")

    # land suitability (most limiting factor)
    slope = read(I / "slope.tif")
    ph = read(R / "prop_phh2o_0_30.tif")

    def grade(v, lim, worse_low=False):
        g = np.ones(v.shape, "uint8")
        for i, t in enumerate(lim, 2):
            g[(v < t) if worse_low else (v > t)] = i
        return g
    factors = {
        "slope": grade(slope, SUIT["slope_deg"]),
        "erosion": grade(np.nan_to_num(A), SUIT["erosion_t_ha"]),
        "acidity": grade(ph, SUIT["ph_low"], worse_low=True),
        "alkalinity": grade(ph, SUIT["ph_high"]),
        "organic carbon": grade(soc, SUIT["soc_g_kg"], worse_low=True),
        "waterlogging": grade(twi, SUIT["twi"]),
    }
    st = np.stack(list(factors.values()))
    suit = st.max(0)
    limiting = st.argmax(0).astype("uint8") + 1
    suit[nonsoil | ~np.isfinite(ph)] = 0
    limiting[suit <= 1] = 0
    names = {1: "S1 Highly suitable", 2: "S2 Moderately suitable", 3: "S3 Marginally suitable", 4: "N Not suitable"}
    write(R / "land_suitability.tif", suit, ["suitability_rainfed_crops"], dtype="uint8", nodata=0, tags={"classes": names})
    write(R / "land_suitability_limiting_factor.tif", limiting, ["main_limitation"], dtype="uint8", nodata=0,
          tags={"classes": {i + 1: k for i, k in enumerate(factors)}})
    spct = {names[k]: round(float(np.mean(suit[suit > 0] == k) * 100), 1) for k in names}
    lim_pct = {k: round(float(np.mean(limiting[suit > 1] == i + 1) * 100), 1) for i, k in enumerate(factors)}
    log(f"  suitability: {spct}")
    log(f"  main limitation where not S1: {lim_pct}")
    save_json(C.OUT / "logs" / "erosion_suitability.json", dict(
        erosion_pct=pct, rusle_median=float(np.nanmedian(A)), rusle_mean=float(np.nanmean(A)),
        R=[float(np.nanmin(Rf)), float(np.nanmax(Rf))], K=[float(np.nanpercentile(K, 2)), float(np.nanpercentile(K, 98))],
        rain_mean_mm=float(np.nanmean(rain)), suitability_pct=spct, limiting_pct=lim_pct, thresholds=SUIT))
    log.done()


if __name__ == "__main__":
    main()
