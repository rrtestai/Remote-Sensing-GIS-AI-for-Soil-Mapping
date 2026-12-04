# Remote-sensing soil mapping: Dharmapuri plateau, Tamil Nadu

This is an end-to-end, reproducible soil-mapping project. It uses only free, open data, which needs no account, key or e-mail. All the software is free and open source: Python, GDAL, QGIS and GRASS. Every number in the report and in the video comes from running this code.

- **Study area:** 77.90–78.50° E, 11.95–12.50° N, about 4,065 km² around Dharmapuri town.
- **Grid:** 30 m, WGS 84 / UTM zone 44N (EPSG:32644).

## Measured vs estimated: read this first

| Layer | What it really is |
|---|---|
| Sentinel-2 / Landsat reflectance, land-surface temperature | Measured by the satellites (surface only) |
| Elevation and terrain | Measured (Copernicus DEM; it is a surface model, so tree heights are included) |
| Soil classes (training labels) | HWSD v2: a 1 km legacy soil map. Not field samples |
| Soil class map (30 m) | XGBoost prediction that reproduces and refines HWSD; accuracy means agreement with HWSD |
| Clay, sand, silt, pH, organic carbon, N, CEC | SoilGrids 2.0 model estimates (250 m), downscaled to 30 m. No lab sample from an open database lies inside the area |
| Soil moisture | OPTRAM relative index (0–1). Not water content |
| Salinity | Surface indicator only. EC is **not** mapped |
| Phosphorus, potassium | **Not mapped**: they need laboratory data |
| Erosion | RUSLE susceptibility estimate. Not measured soil loss |

WoSIS lab profiles (55 in Tamil Nadu) were compared with SoilGrids:
- pH: r = 0.96
- clay: r = 0.89
- sand: r = 0.94
- organic carbon: overestimated by 8.5 g/kg on average

WoSIS helped train SoilGrids, so this comparison is **not** independent validation.

## Results of this run

| | |
|---|---|
| Sentinel-2 L2A | 12 scenes (6 clear dates, Feb–Mar 2025, tiles 43PHP + 44PKU) |
| Landsat 8/9 C2 L2 | 8 scenes |
| Cross-sensor check (S2 vs Landsat) | r = 0.93 (red), 0.93 / 0.94 (SWIR1 / SWIR2) |
| Terrain | 271–1,290 m; 2,905 km of streams; drainage density 0.71 km/km² |
| Reference points | 2,100 (700 per class), 168 spatial blocks of 5 km |
| XGBoost (best) | random 70/30: 92.9 % OA; **spatial CV (5 km blocks): 85.1 % OA, kappa 0.78** |
| Random Forest / SVM (spatial CV) | 80.6 % / 73.5 % |
| Final map | red sandy clay loam 2,619 km² · black clay (Vertisols) 898 km² · red clay loam, uplands 429 km² |
| Erosion (RUSLE) | 88.4 % very low; 2.0 % high or very high (98 % of that on slopes > 10°) |
| Suitability, rainfed crops | S1 54.8 % · S2 23.8 % · S3 9.5 % · N 12.0 % |

## Folder structure

```
soilmap/
  config.py                study area, CRS, dates, class mapping
  run_all.py               runs every step in order
  requirements.txt
  src/
    common.py              grid, raster I/O, logging
    gistools.py            runs GDAL / qgis_process from the QGIS install (Windows, Linux, macOS)
    features.py            the 34-layer covariate stack
    01_download.py         Sentinel-2, Landsat, DEM, SoilGrids, HWSD, WoSIS, CHIRPS, WorldCover, OSM
    02_preprocess.py       cloud masking, reprojection, median + bare-soil composites, cross-sensor check
    03_indices.py          NDVI SAVI EVI BSI NDMI NDWI clay/iron ratios NBR2 SI brightness
    04_terrain.py          gdaldem, GRASS r.watershed, curvature, TWI, drainage density, TPI, LS
    05_reference.py        HWSD labels, sampling, SoilGrids 0-30 cm, WoSIS check, WorldCover masks
    06_classify.py         RF, XGBoost, SVM, k-means, random and spatial CV, uncertainty
    07_properties.py       SoilGrids downscaling, USDA texture, OPTRAM moisture, salinity indicator
    08_erosion_suitability.py  RUSLE, FAO-style suitability
    09_export.py           COG GeoTIFFs, GeoPackage, Shapefile, styles
    10_figures.py          report figures
    11_report.py           PDF technical report
    12_video_assets.py     (optional) assets for the explainer video
  qgis/
    make_project.py        builds the .qgz and exports 4 print layouts (runs in QGIS's Python)
    gui_shots.py           QGIS renders images of its own window offscreen (for the video)
  video/                   optional explainer video: script.py, narration.py (Kokoro), record.py, web/
  docs/                    full documentation (Soil_Mapping_Code_Documentation.pdf/.html), build_docs.py
  data/raw, data/interim   downloaded clips and intermediate rasters (about 4.8 GB)
  outputs/
    rasters/ (+ cog/)      all result GeoTIFFs; 44 Cloud-Optimised GeoTIFFs
    vectors/               soil_mapping_dharmapuri.gpkg, shapefile/, reference.gpkg
    qgis/                  soil_mapping_dharmapuri.qgz, layout_*.pdf/png, screens/
    figures/               16 report figures
    logs/                  the console output of every step + metrics JSON
    report/                Soil_Mapping_Dharmapuri_Technical_Report.pdf
```

## Documentation

`docs/Soil_Mapping_Code_Documentation.pdf` covers the following:
- installation on Windows, Linux and macOS;
- every step explained, with its real output;
- the 26 errors met during development and how each was fixed;
- troubleshooting, and using another study area;
- the complete source code.

## How to run

1. Install **QGIS** (free, qgis.org; tested with 3.44 LTR). It provides GDAL, GRASS and the QGIS Python.
2. Set up Python 3.11+:
   ```
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   ```
3. Run everything:
   ```
   .venv\Scripts\python run_all.py
   ```
   You can also run single steps, for example `run_all.py 06 07`.
4. Open `outputs/qgis/soil_mapping_dharmapuri.qgz` in QGIS.

Downloads read only the study-area window of each Cloud-Optimised GeoTIFF. The full run takes about 1 hour, about 25 minutes of which is the paced SoilGrids point queries (ISRIC fair-use: at most 5 calls per minute).

To map another area, change `BBOX`, `CRS` and the dates in `config.py`. Then check which HWSD units occur there (`WRB_TO_GROUP`).

## Licences of the data

- Copernicus Sentinel-2 and DEM: ESA, free licence.
- Landsat: USGS, public domain.
- SoilGrids and WoSIS: ISRIC, CC-BY 4.0.
- HWSD v2: FAO/IIASA.
- CHIRPS: UCSB CHC, public domain.
- ESA WorldCover: CC-BY 4.0.
- OpenStreetMap: ODbL.

## Next step

Run a stratified field campaign of 60–100 sites, placed with the uncertainty map and conditioned Latin hypercube sampling. Get laboratory results for texture, pH, OC, EC, N, P and K. Then retrain this same pipeline on those samples and validate it on an independent subset.
