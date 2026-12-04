"""Step 9 - GIS-ready outputs.

  * every raster in outputs/rasters is rewritten as a Cloud-Optimised GeoTIFF (gdal_translate -of COG)
  * class maps are sieved to a 1 ha minimum mapping unit and vectorised to GeoPackage (+ one Shapefile)
  * training points carry the model prediction and probability, for checking in QGIS
  * OSM layers, the study-area boundary and WoSIS profiles are added to the GeoPackage
  * colour/legend definitions are written to outputs/styles.json (used by QGIS, the figures and the video)
"""
from __future__ import annotations

import json
import shutil

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes, sieve
from shapely.geometry import box, shape

from common import C, Log, grid, load_json, read, save_json
import gistools

R = C.OUT / "rasters"
V = C.OUT / "vectors"
GPKG = V / "soil_mapping_dharmapuri.gpkg"

SOIL_COLORS = {1: "#c8553d", 2: "#2f2a28", 3: "#e0a458"}
STYLES = {
    "soil_class": {"colors": SOIL_COLORS},
    "erosion_class": {"names": {1: "Very low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very high"},
                      "colors": {1: "#1a9850", 2: "#91cf60", 3: "#fee08b", 4: "#fc8d59", 5: "#d73027"}},
    "land_suitability": {"names": {1: "S1 Highly suitable", 2: "S2 Moderately suitable", 3: "S3 Marginally suitable",
                                   4: "N Not suitable"},
                         "colors": {1: "#1b7837", 2: "#7fbf7b", 3: "#fdb863", 4: "#b2182b"}},
    "texture": {"names": {6: "Sandy clay loam", 4: "Clay loam", 1: "Clay", 7: "Loam"},
                "colors": {6: "#d9a05b", 4: "#a0522d", 1: "#5c3a21", 7: "#c2b280"}},
}


def main():
    log = Log("09_export")
    meta = {int(k): v for k, v in load_json(C.INTERIM / "classes.json").items()}
    STYLES["soil_class"]["names"] = {k: v["name"] for k, v in meta.items()}
    g = grid()
    if GPKG.exists():
        GPKG.unlink()

    # study area + OSM context
    aoi = gpd.GeoDataFrame(dict(name=[C.STUDY_AREA], area_km2=[g["width"] * g["height"] * C.RES ** 2 / 1e6]),
                           geometry=[box(*g["bounds"])], crs=C.CRS)
    aoi.to_file(GPKG, layer="study_area", driver="GPKG")
    for lyr in ("roads", "places", "rivers", "water"):
        try:
            d = gpd.read_file(C.RAW / "osm" / "osm.gpkg", layer=lyr).to_crs(C.CRS)
            d = d[d.intersects(aoi.geometry.iloc[0])]
            d.to_file(GPKG, layer=f"osm_{lyr}", driver="GPKG")
            log(f"  osm_{lyr}: {len(d)}")
        except Exception as ex:  # noqa: BLE001
            log(f"  osm_{lyr}: {ex}")

    # class rasters -> polygons (1 ha minimum mapping unit = 11 cells of 30 m)
    def vectorise(raster, layer, names, mmu_cells=11):
        a = read(R / raster)
        a = np.nan_to_num(a).astype("uint8")
        s = sieve(a, size=mmu_cells, connectivity=8)
        s[a == 0] = 0
        polys = [dict(code=int(v), name=names.get(int(v), str(int(v))), geometry=shape(geom))
                 for geom, v in shapes(s, mask=s > 0, transform=g["transform"], connectivity=8)]
        gdf = gpd.GeoDataFrame(polys, crs=C.CRS)
        gdf["area_ha"] = gdf.area / 1e4
        gdf.to_file(GPKG, layer=layer, driver="GPKG")
        diss = gdf.dissolve("code", aggfunc={"name": "first", "area_ha": "sum"}).reset_index()
        log(f"  {layer}: {len(gdf)} polygons; " + ", ".join(f"{r['name']} {r['area_ha'] / 100:.0f} km2" for _, r in diss.iterrows()))
        return gdf

    soil = vectorise("soil_class_final.tif", "soil_classes", STYLES["soil_class"]["names"])
    shp = V / "shapefile"
    shp.mkdir(exist_ok=True)
    soil.to_file(shp / "soil_classes_dharmapuri.shp")
    log(f"  Shapefile: {shp / 'soil_classes_dharmapuri.shp'}")
    vectorise("erosion_class.tif", "erosion_classes", STYLES["erosion_class"]["names"])
    vectorise("land_suitability.tif", "land_suitability", STYLES["land_suitability"]["names"])
    tex_names = {i + 1: n for i, n in enumerate(["Clay", "Silty clay", "Sandy clay", "Clay loam", "Silty clay loam",
                                                 "Sandy clay loam", "Loam", "Silt loam", "Sandy loam", "Silt",
                                                 "Loamy sand", "Sand"])}
    vectorise("texture_from_soil_units.tif", "texture_soil_units", tex_names)

    # training points with predictions
    pts = gpd.read_file(C.OUT / "vectors" / "reference.gpkg", layer="training_points")
    pred = read(R / "soil_class_final.tif")
    prob = read(R / "soil_class_probability.tif")
    pts["predicted"] = pred[pts.row, pts.col].astype(int)
    pts["p_max"] = np.nanmax(prob[:, pts.row, pts.col], 0).round(3)
    pts["agrees"] = pts.predicted == pts.cls
    pts.to_file(GPKG, layer="training_points", driver="GPKG")
    log(f"  training_points: {len(pts)} (map agrees with label at {pts.agrees.mean() * 100:.1f}% - these were used for training)")
    hw = gpd.read_file(C.OUT / "vectors" / "reference.gpkg", layer="hwsd2_soil_units")
    hw.to_file(GPKG, layer="hwsd2_soil_units", driver="GPKG")
    if (V / "wosis_profiles_tamilnadu.gpkg").exists():
        w = gpd.read_file(V / "wosis_profiles_tamilnadu.gpkg")
        w.to_file(GPKG, layer="wosis_profiles_tamilnadu", driver="GPKG")
        log(f"  wosis_profiles_tamilnadu: {len(w)}")

    # rasters -> Cloud-Optimised GeoTIFF
    cog = R / "cog"
    cog.mkdir(exist_ok=True)
    for f in sorted(R.glob("*.tif")):
        out = cog / f.name
        gistools.run(["gdal_translate", "-of", "COG", "-co", "COMPRESS=DEFLATE", "-co", "OVERVIEWS=AUTO", str(f), str(out)])
    for f in ["dem.tif", "slope.tif", "aspect.tif", "hillshade.tif", "terrain_derived.tif", "terrain_position.tif",
              "s2_median.tif", "s2_baresoil.tif", "indices_median.tif", "indices_baresoil.tif", "landsat_median.tif",
              "soilgrids_0_30.tif", "worldcover.tif", "flow_acc.tif", "streams.tif", "rain_mean_annual.tif"]:
        gistools.run(["gdal_translate", "-of", "COG", "-co", "COMPRESS=DEFLATE", "-co", "OVERVIEWS=AUTO",
                   str(C.INTERIM / f), str(cog / ("input_" + f))])
    info = gistools.run(["gdalinfo", str(cog / "soil_class_final.tif")])
    (C.OUT / "logs" / "gdalinfo_soil_class_final.txt").write_text(info, encoding="utf-8")
    log(f"  {len(list(cog.glob('*.tif')))} Cloud-Optimised GeoTIFFs in {cog}")
    save_json(C.OUT / "styles.json", STYLES)
    log.done()


if __name__ == "__main__":
    main()
