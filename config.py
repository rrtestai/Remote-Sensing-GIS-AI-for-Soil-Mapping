"""Project settings for the Dharmapuri (Tamil Nadu) remote-sensing soil mapping project.

Everything here is free and open data that needs no account, key or e-mail:
  Sentinel-2 L2A  - Element84 Earth Search STAC (AWS open data, COGs)
  Landsat 8/9 L2  - Microsoft Planetary Computer STAC (anonymous SAS token)
  Copernicus DEM  - GLO-30 COGs on AWS open data
  SoilGrids 2.0   - ISRIC WCS (250 m model predictions, CC-BY 4.0)
  WoSIS           - ISRIC WFS (measured soil profiles, CC-BY 4.0)
  HWSD v2         - FAO/IIASA Harmonized World Soil Database (1 km legacy soil map)
  CHIRPS v3       - UCSB Climate Hazards Center rainfall (public domain)
  OpenStreetMap   - roads, settlements, water (ODbL)
ERA5-Land is NOT used: its download service needs a registered account.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "outputs"
for d in (RAW, INTERIM, OUT, OUT / "rasters", OUT / "vectors", OUT / "figures", OUT / "logs", OUT / "report"):
    d.mkdir(parents=True, exist_ok=True)

STUDY_AREA = "Dharmapuri plateau, Dharmapuri district, Tamil Nadu, India"
# lon/lat bounding box (WGS84)
BBOX = (77.90, 11.95, 78.50, 12.50)
CRS = "EPSG:32644"          # WGS 84 / UTM zone 44N
RES = 30.0                  # analysis grid (m) - matches Copernicus DEM / Landsat

# Dry season (pre-monsoon) = least vegetation, most exposed soil, fewest clouds
S2_DATES = "2025-01-15/2025-04-30"
S2_MAX_CLOUD = 15           # scene-level cloud % filter (pixel masking uses SCL afterwards)
S2_MAX_SCENES = 12          # 6 clear dates x 2 MGRS tiles (43PHP + 44PKU)
LS_DATES = "2025-01-15/2025-04-30"
LS_MAX_SCENES = 4

CHIRPS_YEARS = list(range(2001, 2025))   # 24 years of annual rainfall

SOILGRIDS_PROPS = ["clay", "sand", "silt", "phh2o", "soc", "nitrogen", "cec", "bdod"]
SOILGRIDS_DEPTHS = ["0-5cm", "5-15cm", "15-30cm"]

# HWSD v2 dominant soil (WRB) -> soil group used in this project.
# Common Indian names follow the NBSS&LUP / ICAR convention.
WRB_TO_GROUP = {
    "LV": "Red soil (Luvisols)",
    "LX": "Red soil (Luvisols)",
    "VR": "Black soil (Vertisols)",
    "LP": "Shallow/rocky soil (Leptosols)",
    "FL": "Alluvial soil (Fluvisols)",
    "PT": "Lateritic soil (Plinthosols)",
    "FR": "Lateritic soil (Plinthosols)",
    "NT": "Red soil (Nitisols)",
}
SEED = 42
