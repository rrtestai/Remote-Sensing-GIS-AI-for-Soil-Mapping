"""Step 12 (optional) - export real project outputs for the explainer video:
DEM mesh heights, map textures (draped on the 3D terrain), figures, QGIS images, code excerpts + real logs.

usage: python src/12_video_assets.py <target folder>
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from common import C, load_json, read, band_names

I, R = C.INTERIM, C.OUT / "rasters"
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else C.OUT / "video_assets"
TEX = DST / "tex"
STEP = 4            # DEM mesh: every 4th cell (120 m)
TW = 1100           # texture width


def hs():
    h = read(I / "hillshade.tif")
    return np.nan_to_num(h, nan=180) / 255.0


HS = None


def save_tex(name, rgba, shade=0.55):
    global HS
    if HS is None:
        HS = hs()
    rgb = rgba[..., :3]
    a = rgba[..., 3:4]
    base = np.repeat(HS[..., None], 3, -1) * 0.85
    lit = rgb * ((1 - shade) + shade * (HS[..., None] * 1.25))
    out = np.clip(base * (1 - a) + lit * a, 0, 1)
    im = Image.fromarray((out * 255).astype("uint8"))
    h = int(round(TW * out.shape[0] / out.shape[1]))
    im.resize((TW, h), Image.LANCZOS).save(TEX / f"{name}.jpg", quality=90)


def cont(name, a, cmap, lo, hi, log=False):
    a = np.array(a, "float32")
    m = np.isfinite(a)
    if log:
        a, lo, hi = np.log10(np.clip(a, 1e-6, None)), np.log10(lo), np.log10(hi)
    x = np.clip((a - lo) / (hi - lo), 0, 1)
    rgba = matplotlib.colormaps[cmap](np.nan_to_num(x))
    rgba[..., 3] = m * 1.0
    save_tex(name, rgba)


def cat(name, a, colors):
    a = np.nan_to_num(a).astype(int)
    rgba = np.zeros(a.shape + (4,))
    for k, c in colors.items():
        rgba[a == int(k)] = matplotlib.colors.to_rgba(c)
    save_tex(name, rgba)


def excerpt(path, start, end):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {"file": str(Path(path).relative_to(C.ROOT)).replace("\\", "/"), "first": start, "lines": lines[start - 1:end]}


def find(path, pattern, n_after, n_before=0):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for i, l in enumerate(lines):
        if re.search(pattern, l):
            return excerpt(path, i + 1 - n_before, i + 1 + n_after)
    raise SystemExit(f"pattern {pattern} not in {path}")


def logtail(step, n=None, grep=None):
    lines = (C.OUT / "logs" / f"{step}.log").read_text(encoding="utf-8").splitlines()
    if grep:
        lines = [l for l in lines if re.search(grep, l)]
    lines = [re.sub(r"[A-Z]:\\[^ ]*\\soilmap\\", r"...\\soilmap\\", l) for l in lines]
    return lines[:n] if n else lines


def main():
    TEX.mkdir(parents=True, exist_ok=True)
    (DST / "img").mkdir(exist_ok=True)
    # DEM mesh
    dem = read(I / "dem.tif")[::STEP, ::STEP]
    dem = np.nan_to_num(dem, nan=float(np.nanmin(dem)))
    dem.astype("<f4").tofile(DST / "dem.bin")
    g = json.loads(json.dumps({"w": dem.shape[1], "h": dem.shape[0], "cell_m": C.RES * STEP, "zmin": float(dem.min()),
                                "zmax": float(dem.max())}))
    # true colour
    med = read(I / "s2_median.tif")
    rgb = np.stack([med[2], med[1], med[0]], -1)
    rgb = np.clip((rgb - 0.02) / 0.14, 0, 1) ** 0.9
    save_tex("truecolor", np.concatenate([np.nan_to_num(rgb), np.ones(rgb.shape[:2] + (1,))], -1), shade=0.35)
    bare = read(I / "s2_baresoil.tif")
    rgb = np.clip((np.stack([bare[2], bare[1], bare[0]], -1) - 0.03) / 0.19, 0, 1) ** 0.9
    save_tex("baresoil", np.concatenate([np.nan_to_num(rgb), np.ones(rgb.shape[:2] + (1,))], -1), shade=0.35)
    ix, ixn = read(I / "indices_median.tif"), band_names(I / "indices_median.tif")
    ib, ibn = read(I / "indices_baresoil.tif"), band_names(I / "indices_baresoil.tif")
    cont("ndvi", ix[ixn.index("NDVI")], "RdYlGn", 0.1, 0.8)
    cont("ndmi", ix[ixn.index("NDMI")], "BrBG", -0.25, 0.35)
    cont("bsi", ib[ibn.index("BSI_bare")], "YlOrBr", -0.25, 0.25)
    cont("clayratio", ib[ibn.index("CLAY_bare")], "copper_r", 1.1, 2.0)
    cont("iron", ib[ibn.index("IRON_bare")], "Reds", 1.0, 2.1)
    cont("elev", read(I / "dem.tif"), "terrain", 270, 1290)
    cont("slope", read(I / "slope.tif"), "viridis", 0, 25)
    td, tdn = read(I / "terrain_derived.tif"), band_names(I / "terrain_derived.tif")
    cont("twi", td[tdn.index("twi")], "Blues", 4, 14)
    cont("flowacc", read(I / "flow_acc.tif"), "Blues", 1, 1e5, log=True)
    sty = load_json(C.OUT / "styles.json")
    sc = sty["soil_class"]["colors"]
    cat("hwsd", read(I / "reference_classes.tif"), sc)
    for f, n in [("soil_class_random.tif", "rf"), ("soil_class_xgboost.tif", "xgb"), ("soil_class_svm.tif", "svm")]:
        cat(n, read(R / f), sc)
    km = read(R / "kmeans_clusters.tif")
    cat("kmeans", km, {i: matplotlib.colormaps["tab10"](i - 1) for i in range(1, 7)})
    cont("uncert", read(R / "soil_class_uncertainty.tif")[0], "magma_r", 0, 0.6)
    cont("soc", read(R / "prop_soc_0_30.tif"), "YlGn", 11, 26)
    cont("ph", read(R / "prop_phh2o_0_30.tif"), "RdYlBu", 6.3, 7.1)
    cont("clay", read(R / "prop_clay_0_30.tif"), "YlOrBr", 30, 37.5)
    cont("moist", read(R / "soil_moisture_optram.tif"), "BrBG", 0, 0.8)
    cat("tex_sg", read(R / "texture_usda.tif"), sty["texture"]["colors"])
    cat("tex_units", read(R / "texture_from_soil_units.tif"), sty["texture"]["colors"])
    cat("erosion", read(R / "erosion_class.tif"), sty["erosion_class"]["colors"])
    cat("suit", read(R / "land_suitability.tif"), sty["land_suitability"]["colors"])
    print("textures:", len(list(TEX.glob("*.jpg"))))

    for p in list((C.OUT / "figures").glob("*.png")) + list((C.OUT / "qgis").glob("layout_*.png")) + \
            list((C.OUT / "qgis" / "screens").glob("qgis_*.png")):
        im = Image.open(p).convert("RGB")
        if im.width > 2200:
            im = im.resize((2200, int(im.height * 2200 / im.width)), Image.LANCZOS)
        im.save(DST / "img" / (p.stem + ".jpg"), quality=90)

    # code excerpts (real source lines) + their real log output
    S = C.ROOT / "src"
    runs = {
        "download": dict(code=find(S / "01_download.py", r"def sentinel2", 10),
                         log=logtail("01_download_s2", 10)),
        "cloud": dict(code=find(S / "02_preprocess.py", r"scl = to_grid\(f, 11", 5),
                      log=logtail("02_preprocess", 8)),
        "bare": dict(code=find(S / "02_preprocess.py", r"bare = \(ndvi < BARE_NDVI", 0, 9),
                     log=logtail("02_preprocess", grep=r"median composite|bare-soil|cross-check")),
        "indices": dict(code=find(S / "03_indices.py", r"def indices", 16), log=logtail("03_indices")[1:13]),
        "terrain": dict(code=find(S / "04_terrain.py", r'run\(\["qgis_process"', 4, 6),
                        log=[l for l in logtail("04_terrain") if not l.startswith("$ gdalbuildvrt")][1:]),
        "twi": dict(code=find(S / "04_terrain.py", r"# Topographic Wetness Index", 7), log=logtail("04_terrain", grep="twi|stream|drainage|terrain_position")),
        "reference": dict(code=find(S / "05_reference.py", r"def sample_points", 12), log=logtail("05_reference", 30)),
        "classify": dict(code=find(S / "06_classify.py", r"def models", 9), log=logtail("06_classify", 12)),
        "spatialcv": dict(code=find(S / "06_classify.py", r"spatial block cross-validation", 13), log=logtail("06_classify", grep=r"spatial CV|best model|top cov")),
        "maps": dict(code=find(S / "06_classify.py", r"final maps: every model", 14), log=logtail("06_classify", grep=r"mapped|agrees|identical|area|k-means")),
        "props": dict(code=find(S / "07_properties.py", r"residual correction", 6, 10), log=logtail("07_properties")),
        "erosion": dict(code=find(S / "08_erosion_suitability.py", r"A = Rf \* K", 1, 9), log=logtail("08_erosion_suitability")),
        "export": dict(code=find(S / "09_export.py", r"def vectorise", 14), log=logtail("09_export")),
    }
    (DST / "runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    facts = dict(grid=g, terrain=load_json(C.OUT / "logs" / "terrain_stats.json"),
                 classes=load_json(C.OUT / "logs" / "classification_metrics.json"),
                 props=load_json(C.OUT / "logs" / "property_stats.json"),
                 erosion=load_json(C.OUT / "logs" / "erosion_suitability.json"),
                 indices=load_json(C.OUT / "logs" / "indices_stats.json"),
                 wosis=load_json(C.OUT / "logs" / "soilgrids_vs_wosis.json") if (C.OUT / "logs" / "soilgrids_vs_wosis.json").exists() else {},
                 styles=sty)
    for k in ("importance",):
        facts["classes"][k] = facts["classes"][k][:12]
    # towns and a sample of training points as fractions of the grid (u = west->east, v = north->south)
    import geopandas as gpd
    from common import grid
    gr = grid()
    l, b, r_, t = gr["bounds"]
    uv = lambda x, y: [round((x - l) / (r_ - l), 4), round((t - y) / (t - b), 4)]  # noqa: E731
    pl = gpd.read_file(C.OUT / "vectors" / "soil_mapping_dharmapuri.gpkg", layer="osm_places")
    pl = pl[pl.place.isin(["town", "city"])]
    facts["towns"] = [[*uv(p.geometry.x, p.geometry.y), n] for p, n in zip(pl.itertuples(), pl["name"])]
    tp = gpd.read_file(C.OUT / "vectors" / "reference.gpkg", layer="training_points").sample(450, random_state=1)
    facts["points"] = [[*uv(p.geometry.x, p.geometry.y), int(p.cls)] for p in tp.itertuples()]
    (DST / "facts.json").write_text(json.dumps(facts, indent=1, default=float), encoding="utf-8")
    print("assets in", DST)


if __name__ == "__main__":
    main()
