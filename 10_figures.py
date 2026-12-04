"""Step 10 - figures for the technical report (matplotlib, from the real outputs)."""
from __future__ import annotations

import json

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, BoundaryNorm, LogNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from common import C, Log, grid, load_json, read, band_names  # noqa: E402

I, R, F = C.INTERIM, C.OUT / "rasters", C.OUT / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "figure.dpi": 100, "savefig.dpi": 170, "savefig.bbox": "tight"})
G = grid()
EXT = [G["bounds"][0] / 1000, G["bounds"][2] / 1000, G["bounds"][1] / 1000, G["bounds"][3] / 1000]
STY = load_json(C.OUT / "styles.json")
HS = read(I / "hillshade.tif")


def base(ax, title):
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)


def cont(ax, a, cmap, title, label, vmin=None, vmax=None, norm=None, hs=True):
    if hs:
        ax.imshow(HS, cmap="gray", extent=EXT, vmin=0, vmax=255)
    im = ax.imshow(a, cmap=cmap, extent=EXT, vmin=vmin, vmax=vmax, norm=norm, alpha=0.78 if hs else 1,
                   interpolation="nearest")
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    base(ax, title)


def cat(ax, a, key, title, legend=True, loc="lower left"):
    names, colors = STY[key]["names"], STY[key]["colors"]
    ks = sorted(int(k) for k in colors if k in names)
    lut = np.zeros((max(ks) + 1, 4))
    for k in ks:
        lut[k] = matplotlib.colors.to_rgba(colors[str(k)])
    a = np.nan_to_num(a).astype(int)
    rgba = lut[np.clip(a, 0, max(ks))]
    rgba[a == 0, 3] = 0
    ax.imshow(HS, cmap="gray", extent=EXT, vmin=0, vmax=255)
    ax.imshow(rgba, extent=EXT, alpha=0.85, interpolation="nearest")
    if legend:
        present = [k for k in ks if np.any(a == k)]
        ax.legend(handles=[Patch(color=colors[str(k)], label=names[str(k)]) for k in present], loc=loc, fontsize=7,
                  framealpha=0.9)
    base(ax, title)


def rgb(b, lo=0.02, hi=0.16, gamma=0.9):
    x = np.clip((b - lo) / (hi - lo), 0, 1) ** gamma
    return np.nan_to_num(x)


def main():
    log = Log("10_figures")
    med = read(I / "s2_median.tif")
    towns = gpd.read_file(C.OUT / "vectors" / "soil_mapping_dharmapuri.gpkg", layer="osm_places")
    towns = towns[towns.place.isin(["town", "city"])]

    # 1 study area
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.imshow(rgb(np.stack([med[2], med[1], med[0]], -1)), extent=EXT)
    for _, t in towns.iterrows():
        ax.plot(t.geometry.x / 1000, t.geometry.y / 1000, "o", ms=4, mfc="white", mec="black")
        ax.annotate(t["name"], (t.geometry.x / 1000, t.geometry.y / 1000), xytext=(4, 3), textcoords="offset points",
                    fontsize=8, color="white", weight="bold")
    ax.set_xlabel("Easting (km, UTM 44N)")
    ax.set_ylabel("Northing (km)")
    ax.set_title("Study area: Dharmapuri plateau - Sentinel-2 true colour, median Feb-Mar 2025")
    fig.savefig(F / "01_study_area.png")
    plt.close(fig)

    # 2 before / after preprocessing
    before = read(I / "s2_before_rgb.tif")
    scenes = pd.read_csv(C.RAW / "sentinel2" / "scenes.csv")
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(rgb(np.moveaxis(before[:3], 0, -1)), extent=EXT)
    base(axs[0], "Before: one raw scene (S2C 43PHP, 11 Feb 2025)")
    scl = before[3]
    cmap = ListedColormap(["#000000", "#ff0000", "#2f2f2f", "#643200", "#00a000", "#ffe65a", "#0000ff", "#808080",
                           "#c0c0c0", "#ffffff", "#64c8ff", "#ff96ff"])
    axs[1].imshow(np.where(scl > 0, scl, np.nan), cmap=cmap, vmin=0, vmax=11, extent=EXT, interpolation="nearest")
    base(axs[1], "Scene Classification Layer (cloud/shadow mask)")
    axs[1].legend(handles=[Patch(color=c, label=n) for c, n in [("#00a000", "vegetation"), ("#ffe65a", "bare soil"),
                                                                 ("#0000ff", "water"), ("#643200", "cloud shadow"),
                                                                 ("#c0c0c0", "cloud"), ("#808080", "unclassified")]],
                  fontsize=7, loc="lower left")
    axs[2].imshow(rgb(np.stack([med[2], med[1], med[0]], -1)), extent=EXT)
    base(axs[2], f"After: {len(scenes)}-scene cloud-masked median, 30 m UTM 44N")
    fig.savefig(F / "02_before_after.png")
    plt.close(fig)

    # 3 bare soil composite
    bare = read(I / "s2_baresoil.tif")
    cnt = read(I / "s2_counts.tif")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
    axs[0].imshow(rgb(np.stack([bare[2], bare[1], bare[0]], -1), 0.03, 0.22), extent=EXT)
    base(axs[0], "Bare-soil composite (NDVI < 0.30 and NBR2 < 0.12)")
    cont(axs[1], np.where(cnt[2] > 0, cnt[2], np.nan), "YlOrBr", "How often the ground was bare", "% of clear dates", 0, 100, hs=True)
    fig.savefig(F / "03_bare_soil.png")
    plt.close(fig)

    # 4 indices
    ix = read(I / "indices_median.tif")
    ixn = band_names(I / "indices_median.tif")
    ib = read(I / "indices_baresoil.tif")
    ibn = band_names(I / "indices_baresoil.tif")
    panels = [("NDVI", ix[ixn.index("NDVI")], "RdYlGn", 0.1, 0.8), ("SAVI", ix[ixn.index("SAVI")], "RdYlGn", 0.05, 0.5),
              ("EVI", ix[ixn.index("EVI")], "RdYlGn", 0.05, 0.55), ("NDMI", ix[ixn.index("NDMI")], "BrBG", -0.25, 0.35),
              ("NDWI", ix[ixn.index("NDWI")], "Blues", -0.7, 0.2), ("BSI (bare)", ib[ibn.index("BSI_bare")], "YlOrBr", -0.25, 0.25),
              ("Clay-mineral ratio B11/B12 (bare)", ib[ibn.index("CLAY_bare")], "copper_r", 1.1, 2.0),
              ("Iron-oxide ratio B4/B2 (bare)", ib[ibn.index("IRON_bare")], "Reds", 1.0, 2.1)]
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.4))
    for ax, (t, a, cm, lo, hi) in zip(axs.ravel(), panels):
        cont(ax, a, cm, t, "", lo, hi, hs=False)
    fig.savefig(F / "04_indices.png")
    plt.close(fig)

    # 5 terrain
    dem = read(I / "dem.tif")
    slope = read(I / "slope.tif")
    td = read(I / "terrain_derived.tif")
    tdn = band_names(I / "terrain_derived.tif")
    acc = read(I / "flow_acc.tif")
    pos = read(I / "terrain_position.tif")
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.4))
    cont(axs[0, 0], dem, "terrain", "Elevation (Copernicus DEM)", "m", 270, 1290)
    cont(axs[0, 1], slope, "viridis", "Slope (gdaldem)", "degrees", 0, 25)
    cont(axs[0, 2], read(I / "aspect.tif"), "twilight", "Aspect (gdaldem)", "degrees", 0, 360)
    cont(axs[0, 3], td[tdn.index("profile_curvature")], "RdBu", "Profile curvature", "1/100 m", -1, 1)
    cont(axs[1, 0], td[tdn.index("twi")], "Blues", "Topographic Wetness Index", "ln(a / tan b)", 4, 14)
    cont(axs[1, 1], acc, "Blues", "Flow accumulation (GRASS r.watershed)", "cells", norm=LogNorm(1, 1e5), hs=False)
    cont(axs[1, 2], td[tdn.index("drainage_density_km_per_km2")], "PuBu", "Drainage density (3 km window)", "km / km2", 0, 2)
    pc = ListedColormap(["#2166ac", "#67a9cf", "#d9f0d3", "#fddbc7", "#ef8a62", "#b2182b"])
    axs[1, 3].imshow(HS, cmap="gray", extent=EXT)
    axs[1, 3].imshow(np.where(pos > 0, pos, np.nan), cmap=pc, vmin=0.5, vmax=6.5, extent=EXT, alpha=0.8, interpolation="nearest")
    axs[1, 3].legend(handles=[Patch(color=pc(i), label=n) for i, n in enumerate(
        ["Valley", "Lower slope", "Flat plain", "Mid slope", "Upper slope", "Ridge / hilltop"])], fontsize=6.5, loc="lower left")
    base(axs[1, 3], "Terrain position (TPI, Weiss 2001)")
    fig.savefig(F / "05_terrain.png")
    plt.close(fig)

    # 6 reference data
    ref = read(I / "reference_classes.tif")
    pts = gpd.read_file(C.OUT / "vectors" / "reference.gpkg", layer="training_points")
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    cat(axs[0], ref, "soil_class", "HWSD v2 soil units (1 km) = training labels")
    for k, c in STY["soil_class"]["colors"].items():
        p = pts[pts.cls == int(k)]
        axs[0].scatter(p.geometry.x / 1000, p.geometry.y / 1000, s=2.5, c=c, edgecolors="white", linewidths=0.2)
    sg = read(I / "soilgrids_0_30.tif")
    sgn = band_names(I / "soilgrids_0_30.tif")
    cont(axs[1], sg[sgn.index("clay_0_30")], "YlOrBr", "SoilGrids 2.0 clay 0-30 cm (250 m model estimate)", "%", 29, 38)
    fig.savefig(F / "06_reference.png")
    plt.close(fig)

    # 7 WoSIS validation of SoilGrids
    wf = C.OUT / "vectors" / "wosis_profiles_tamilnadu.gpkg"
    if wf.exists():
        w = gpd.read_file(wf)
        pairs = [("phaq", "sg_phh2o", "pH (H2O)"), ("orgc", "sg_soc", "Organic carbon g/kg"), ("clay", "sg_clay", "Clay %"),
                 ("sand", "sg_sand", "Sand %")]
        fig, axs = plt.subplots(1, 4, figsize=(16, 4))
        for ax, (m, s, lab) in zip(axs, pairs):
            if m not in w or s not in w:
                continue
            d = w[[m, s, "positional_uncertainty"]].dropna()
            good = d.positional_uncertainty == "Circa 100 m"
            ax.scatter(d[m][~good], d[s][~good], s=18, c="#bbbbbb", label="located > 1 km")
            ax.scatter(d[m][good], d[s][good], s=18, c="#c8553d", label="located ~100 m")
            lo, hi = np.nanmin([d[m].min(), d[s].min()]), np.nanmax([d[m].max(), d[s].max()])
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            r = np.corrcoef(d[m], d[s])[0, 1] if len(d) > 2 else np.nan
            rmse = np.sqrt(np.mean((d[s] - d[m]) ** 2))
            ax.set_title(f"{lab}\nn={len(d)}, r={r:.2f}, RMSE={rmse:.2f}, bias={np.mean(d[s] - d[m]):+.2f}", fontsize=9)
            ax.set_xlabel("Measured in lab (WoSIS)")
            ax.set_ylabel("SoilGrids estimate")
            ax.legend(fontsize=7)
        fig.suptitle("SoilGrids vs laboratory-measured topsoil (0-30 cm), WoSIS profiles in Tamil Nadu - "
                     "NOT independent (WoSIS helped train SoilGrids)", fontweight="bold", y=1.04)
        fig.subplots_adjust(wspace=0.3)
        fig.savefig(F / "07_wosis_check.png")
        plt.close(fig)

    # 8 classification maps
    cm = load_json(C.OUT / "logs" / "classification_metrics.json")
    fig, axs = plt.subplots(1, 4, figsize=(20, 5.4))
    for ax, (f, t) in zip(axs, [("soil_class_random.tif", "Random Forest"), ("soil_class_xgboost.tif", "XGBoost"),
                                ("soil_class_svm.tif", "SVM (RBF)")]):
        oa = cm["results"][t]["spatial_cv_5km_blocks"]["overall_accuracy"]
        cat(ax, read(R / f), "soil_class", f"{t} - spatial-CV OA {oa:.1%}", legend=(t == "Random Forest"))
    km = read(R / "kmeans_clusters.tif")
    axs[3].imshow(HS, cmap="gray", extent=EXT)
    axs[3].imshow(np.where(km > 0, km, np.nan), cmap="tab10", vmin=0.5, vmax=10.5, extent=EXT, alpha=0.8, interpolation="nearest")
    base(axs[3], f"k-means, 6 clusters (unsupervised) - ARI {cm['kmeans_ari']:.3f}")
    fig.savefig(F / "08_models.png")
    plt.close(fig)

    # 9 confusion matrices
    names = [cm["classes"][k]["name"] for k in sorted(cm["classes"], key=int)]
    short = [n.replace("Red soil - ", "Red ").replace("Black soil - ", "Black ").replace(", uplands", " (upl.)") for n in names]
    best = cm["best"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, t in [(axs[0], "random_70_30", "random 70/30 split"), (axs[1], "spatial_cv_5km_blocks", "spatial CV, 5 km blocks")]:
        mtx = np.array(cm["results"][best][key]["confusion"])
        ax.imshow(mtx / mtx.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(len(mtx)):
            for j in range(len(mtx)):
                ax.text(j, i, str(mtx[i, j]), ha="center", va="center", color="white" if mtx[i, j] / mtx[i].sum() > 0.5 else "black")
        ax.set_xticks(range(len(short)), short, rotation=20, ha="right")
        ax.set_yticks(range(len(short)), short)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Reference (HWSD label)")
        r = cm["results"][best][key]
        ax.set_title(f"{best}, {t}\nOA {r['overall_accuracy']:.1%}, kappa {r['kappa']:.2f}, macro-F1 {r['macro_f1']:.2f}")
    fig.savefig(F / "09_confusion.png")
    plt.close(fig)

    # 10 model comparison + importance
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    models = list(cm["results"])
    x = np.arange(len(models))
    for off, key, col, lab in [(-0.18, "random_70_30", "#9ecae1", "random 70/30"), (0.18, "spatial_cv_5km_blocks", "#08519c", "spatial CV (5 km blocks)")]:
        v = [cm["results"][m][key]["overall_accuracy"] for m in models]
        axs[0].bar(x + off, v, 0.34, color=col, label=lab)
        for xi, vi in zip(x + off, v):
            axs[0].text(xi, vi + 0.01, f"{vi:.1%}", ha="center", fontsize=8)
    axs[0].set_xticks(x, models)
    axs[0].set_ylim(0, 1.05)
    axs[0].set_ylabel("Overall accuracy vs HWSD labels")
    axs[0].legend(loc="lower right")
    axs[0].set_title("Model comparison - random split is optimistic")
    imp = cm["importance"][:15][::-1]
    axs[1].barh([n for n, _ in imp], [v for _, v in imp], color="#c8553d")
    axs[1].set_title("Permutation importance (Random Forest)")
    axs[1].set_xlabel("drop in accuracy when shuffled")
    fig.savefig(F / "10_model_comparison.png")
    plt.close(fig)

    # 11 final soil map + uncertainty
    fin = read(R / "soil_class_final.tif")
    unc = read(R / "soil_class_uncertainty.tif")
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.3))
    cat(axs[0], fin, "soil_class", f"Final soil class map ({best}, 30 m)")
    cont(axs[1], unc[0], "magma_r", "Uncertainty: 1 - highest class probability", "", 0, 0.6)
    fig.savefig(F / "11_soil_map_uncertainty.png")
    plt.close(fig)

    # 12 properties
    ps = load_json(C.OUT / "logs" / "property_stats.json")["properties"]
    keys = ["clay_0_30", "sand_0_30", "silt_0_30", "phh2o_0_30", "soc_0_30", "nitrogen_0_30", "cec_0_30"]
    cms = ["YlOrBr", "Oranges", "BuPu", "RdYlBu", "YlGn", "PuBuGn", "GnBu"]
    fig, axs = plt.subplots(2, 4, figsize=(18, 8.6))
    for ax, k, cmn in zip(axs.ravel(), keys, cms):
        a = read(R / f"prop_{k}.tif")
        cont(ax, a, cmn, f"{ps[k]['label']} (CV R2 {ps[k]['cv_r2_240m']:.2f})", ps[k]["unit"],
             np.nanpercentile(a, 2), np.nanpercentile(a, 98))
    cont(axs[1, 3], read(R / "prop_soc_pi90_width.tif"), "Greys", "SoilGrids SOC 90% interval width", "g/kg")
    fig.suptitle("Soil properties 0-30 cm: SoilGrids estimates downscaled to 30 m (not measurements)", fontweight="bold")
    fig.savefig(F / "12_properties.png")
    plt.close(fig)

    # 13 texture comparison
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    cat(axs[0], read(R / "texture_usda.tif"), "texture", "USDA texture from SoilGrids fractions")
    cat(axs[1], read(R / "texture_from_soil_units.tif"), "texture", "USDA texture recorded for the mapped HWSD units")
    fig.savefig(F / "13_texture.png")
    plt.close(fig)

    # 14 moisture + salinity
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    cont(axs[0], read(R / "soil_moisture_optram.tif"), "BrBG", "Relative surface moisture (OPTRAM), Feb-Mar 2025", "0 dry - 1 wet", 0, 0.8)
    cont(axs[1], read(R / "salinity_indicator_si.tif"), "PuRd", "Surface salinity indicator SI (not EC)", "sqrt(B2 x B4)", 0.04, 0.12)
    fig.savefig(F / "14_moisture_salinity.png")
    plt.close(fig)

    # 15 erosion
    ef = read(R / "erosion_factors.tif")
    A = read(R / "erosion_rusle_t_ha_yr.tif")
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.6))
    cont(axs[0, 0], ef[0], "Blues", "R - rainfall erosivity (CHIRPS 2001-2024)", "MJ mm/ha/h/yr")
    cont(axs[0, 1], ef[1], "YlOrBr", "K - soil erodibility (EPIC)", "t ha h/ha/MJ/mm")
    cont(axs[0, 2], ef[2], "magma_r", "LS - slope length & steepness", "", norm=LogNorm(0.05, 30))
    cont(axs[1, 0], ef[3], "RdYlGn_r", "C - cover factor from NDVI", "", 0, 0.6)
    cont(axs[1, 1], A, "inferno_r", "A = R K LS C P", "t/ha/yr", norm=LogNorm(0.1, 100))
    cat(axs[1, 2], read(R / "erosion_class.tif"), "erosion_class", "Erosion susceptibility class")
    fig.savefig(F / "15_erosion.png")
    plt.close(fig)

    # 16 suitability
    lim = read(R / "land_suitability_limiting_factor.tif")
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    cat(axs[0], read(R / "land_suitability.tif"), "land_suitability", "Land suitability - rainfed field crops (screening)")
    lc = ListedColormap(["#8c510a", "#d73027", "#fdae61", "#abd9e9", "#1a9850", "#4575b4"])
    axs[1].imshow(HS, cmap="gray", extent=EXT)
    axs[1].imshow(np.where(lim > 0, lim, np.nan), cmap=lc, vmin=0.5, vmax=6.5, extent=EXT, alpha=0.8, interpolation="nearest")
    axs[1].legend(handles=[Patch(color=lc(i), label=n) for i, n in enumerate(
        ["slope", "erosion", "acidity", "alkalinity", "organic carbon", "waterlogging"])], fontsize=7, loc="lower left")
    base(axs[1], "Main limiting factor (where not S1)")
    fig.savefig(F / "16_suitability.png")
    plt.close(fig)
    log(f"  {len(list(F.glob('*.png')))} figures in {F}")
    log.done()


if __name__ == "__main__":
    main()
