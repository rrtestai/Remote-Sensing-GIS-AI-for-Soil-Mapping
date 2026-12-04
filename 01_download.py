"""Step 1 - download every input dataset for the study area (free, no account).

Only the part of each dataset that covers the study area is transferred: the satellite
and DEM files are Cloud-Optimised GeoTIFFs, so GDAL reads just the needed tiles over HTTP.

usage: python src/01_download.py [s2 landsat dem soilgrids hwsd wosis chirps osm]
"""
from __future__ import annotations

import io
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from common import C, GDAL_ENV, UA, Log, save_json

RAW = C.RAW
BUF = 0.02  # degrees of padding around the study area, so edges survive reprojection
B = (C.BBOX[0] - BUF, C.BBOX[1] - BUF, C.BBOX[2] + BUF, C.BBOX[3] + BUF)


def clip_cog(href: str, out_res: float | None = None, resampling=Resampling.average, bbox=B):
    """Read the study-area window of a remote COG in its own CRS. Returns (array, profile)."""
    with rasterio.open(href) as src:
        l, b, r, t = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
        win = from_bounds(l, b, r, t, src.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        scale = 1.0 if out_res is None else src.res[0] / out_res
        h, w = int(round(win.height * scale)), int(round(win.width * scale))
        arr = src.read(1, window=win, out_shape=(h, w), resampling=resampling)
        tr = src.window_transform(win) * rasterio.Affine.scale(win.width / w, win.height / h)
        prof = dict(driver="GTiff", crs=src.crs, transform=tr, width=w, height=h, dtype=arr.dtype,
                    nodata=src.nodata, compress="deflate", tiled=True)
    return arr, prof


# ---------------------------------------------------------------- Sentinel-2 L2A
S2_BANDS = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22", "scl"]
S2_NAMES = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "SCL"]


def sentinel2(log):
    from pystac_client import Client
    cat = Client.open("https://earth-search.aws.element84.com/v1")
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=C.BBOX, datetime=C.S2_DATES,
                            query={"eo:cloud_cover": {"lt": C.S2_MAX_CLOUD}}).items())
    log(f"Sentinel-2 L2A scenes found (cloud < {C.S2_MAX_CLOUD}%): {len(items)}")
    # the study area spans MGRS tiles 43PHP and 44PKU: keep dates where both tiles are clear
    by_date = {}
    for it in items:
        if it.id.endswith("_0_L2A") or it.id.endswith("_1_L2A"):
            by_date.setdefault(it.datetime.date(), {})[it.properties["grid:code"]] = it
    dates = [d for d, v in by_date.items() if len(v) == 2]
    dates.sort(key=lambda d: max(i.properties["eo:cloud_cover"] for i in by_date[d].values()))
    dates = sorted(dates[: C.S2_MAX_SCENES // 2])
    log(f"clear dates covering both tiles: {', '.join(str(d) for d in dates)}")
    chosen = [it for d in dates for it in by_date[d].values()]
    rows = []
    out = RAW / "sentinel2"
    out.mkdir(parents=True, exist_ok=True)

    def one(it):
        f = out / f"{it.id}.tif"
        if not f.exists():
            arrs, prof = [], None
            for a in S2_BANDS:
                arr, p = clip_cog(it.assets[a].href, out_res=20.0,
                                  resampling=Resampling.nearest if a == "scl" else Resampling.average)
                if prof is None:
                    prof = p
                arrs.append(arr[: prof["height"], : prof["width"]])
            prof.update(count=len(arrs), dtype="uint16", nodata=0)
            with rasterio.open(f, "w", **prof) as dst:
                dst.write(np.stack(arrs).astype("uint16"))
                for i, n in enumerate(S2_NAMES, 1):
                    dst.set_band_description(i, n)
                dst.update_tags(datetime=str(it.datetime), cloud_cover=it.properties["eo:cloud_cover"],
                                mgrs=it.properties["grid:code"], boa_offset=it.properties.get("earthsearch:boa_offset_applied", ""),
                                processing_baseline=it.properties.get("s2:processing_baseline", ""))
        with rasterio.open(f) as s:
            return dict(id=it.id, date=str(it.datetime.date()), tile=it.properties["grid:code"],
                        cloud=round(it.properties["eo:cloud_cover"], 2), crs=str(s.crs), size=f"{s.width}x{s.height}",
                        baseline=it.properties.get("s2:processing_baseline", ""),
                        boa_offset_applied=it.properties.get("earthsearch:boa_offset_applied", ""), file=f.name)

    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(one, chosen):
            rows.append(r)
            log(f"  {r['id']}  cloud {r['cloud']:>6}%  {r['crs']}  {r['size']} px @20 m")
    pd.DataFrame(rows).to_csv(out / "scenes.csv", index=False)


# ---------------------------------------------------------------- Landsat 8/9 C2 L2
LS_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22", "lwir11", "qa_pixel"]


def landsat(log):
    from pystac_client import Client
    tok = requests.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/landsateuwest/landsat-c2",
                       headers=UA, timeout=60).json()["token"]
    cat = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    items = list(cat.search(collections=["landsat-c2-l2"], bbox=C.BBOX, datetime=C.LS_DATES,
                            query={"eo:cloud_cover": {"lt": 5}, "platform": {"in": ["landsat-8", "landsat-9"]}}).items())
    log(f"Landsat 8/9 Collection-2 Level-2 scenes found (cloud < 5%): {len(items)}")
    items.sort(key=lambda i: i.properties["eo:cloud_cover"])
    # keep the clearest scene for each WRS path/row so the whole area is covered twice
    seen, chosen = {}, []
    for it in items:
        k = (it.properties["landsat:wrs_path"], it.properties["landsat:wrs_row"])
        if seen.get(k, 0) < 2:
            seen[k] = seen.get(k, 0) + 1
            chosen.append(it)
    out = RAW / "landsat"
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def one(it):
        f = out / f"{it.id}.tif"
        if not f.exists():
            arrs, prof = [], None
            for a in LS_BANDS:
                arr, p = clip_cog(it.assets[a].href + "?" + tok, resampling=Resampling.nearest)
                if prof is None:
                    prof = p
                arrs.append(arr[: prof["height"], : prof["width"]])
            prof.update(count=len(arrs), dtype="uint16", nodata=0)
            with rasterio.open(f, "w", **prof) as dst:
                dst.write(np.stack(arrs).astype("uint16"))
                for i, n in enumerate(LS_BANDS, 1):
                    dst.set_band_description(i, n)
                dst.update_tags(datetime=str(it.datetime), cloud_cover=it.properties["eo:cloud_cover"],
                                platform=it.properties["platform"])
        with rasterio.open(f) as s:
            nz = float((s.read(1) > 0).mean())
        return dict(id=it.id, date=str(it.datetime.date()), platform=it.properties["platform"],
                    path_row=f'{it.properties["landsat:wrs_path"]}/{it.properties["landsat:wrs_row"]}',
                    cloud=it.properties["eo:cloud_cover"], coverage=round(nz, 3), file=f.name)

    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(one, chosen):
            rows.append(r)
            log(f"  {r['id']}  {r['platform']}  cloud {r['cloud']}%  covers {r['coverage']:.0%} of the clip")
    pd.DataFrame(rows).to_csv(out / "scenes.csv", index=False)


# ---------------------------------------------------------------- Copernicus DEM GLO-30
def dem(log):
    out = RAW / "dem"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for lat in range(int(np.floor(B[1])), int(np.floor(B[3])) + 1):
        for lon in range(int(np.floor(B[0])), int(np.floor(B[2])) + 1):
            n = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
            tiles.append((n, f"https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"))
    for n, u in tiles:
        f = out / f"{n}.tif"
        if not f.exists():
            arr, prof = clip_cog(u, resampling=Resampling.nearest)
            prof.update(count=1)
            with rasterio.open(f, "w", **prof) as dst:
                dst.write(arr, 1)
        with rasterio.open(f) as s:
            a = s.read(1)
            log(f"  {n}: {s.width}x{s.height} px, {s.res[0]*3600:.2f} arc-sec, elevation {a.min():.0f}-{a.max():.0f} m")


# ---------------------------------------------------------------- SoilGrids 2.0 (ISRIC WCS)
def soilgrids(log):
    out = RAW / "soilgrids"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, d, "mean") for p in C.SOILGRIDS_PROPS for d in C.SOILGRIDS_DEPTHS]
    jobs += [(p, "0-5cm", q) for p in ["clay", "sand", "phh2o", "soc"] for q in ("Q0.05", "Q0.95")]
    for p, d, stat in jobs:
        f = out / f"{p}_{d}_{stat}.tif"
        if f.exists():
            continue
        url = (f"https://maps.isric.org/mapserv?map=/map/{p}.map&SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage"
               f"&COVERAGEID={p}_{d}_{stat}&FORMAT=image/tiff&SUBSET=long({B[0]},{B[2]})&SUBSET=lat({B[1]},{B[3]})"
               "&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/4326&OUTPUTCRS=http://www.opengis.net/def/crs/EPSG/0/4326")
        for attempt in range(4):
            r = requests.get(url, headers=UA, timeout=180)
            if r.status_code == 200 and r.content[:2] in (b"II", b"MM"):
                f.write_bytes(r.content)
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"SoilGrids {p} {d} {stat}: HTTP {r.status_code}")
        with rasterio.open(f) as s:
            a = s.read(1)
            v = a[a != s.nodata] if s.nodata is not None else a
        log(f"  {p:9s} {d:8s} {stat:6s} {s.width}x{s.height} px  raw range {v.min()}-{v.max()}")


# ---------------------------------------------------------------- HWSD v2 (FAO/IIASA)
def hwsd(log):
    out = RAW / "hwsd2"
    out.mkdir(parents=True, exist_ok=True)
    for z in ("HWSD2_RASTER.zip", "HWSD2_DB.zip"):
        if not (out / z).exists():
            r = requests.get(f"https://s3.eu-west-1.amazonaws.com/data.gaezdev.aws.fao.org/HWSD/{z}", headers=UA, timeout=600)
            (out / z).write_bytes(r.content)
        sub = out / ("raster" if "RASTER" in z else "db")
        if not sub.exists():
            with zipfile.ZipFile(out / z) as zf:       # downloaded file: refuse paths that escape the folder
                for m in zf.namelist():
                    if not (sub / m).resolve().is_relative_to(sub.resolve()):
                        raise RuntimeError(f"unsafe path in {z}: {m}")
                zf.extractall(sub)
    # local ENVI-style .bil: GDAL must list the folder to find the .hdr sidecar
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="FALSE"), rasterio.open(out / "raster" / "HWSD2.bil") as src:
        win = from_bounds(*B, src.transform).round_offsets().round_lengths()
        a = src.read(1, window=win)
        prof = dict(driver="GTiff", crs="EPSG:4326", transform=src.window_transform(win), width=a.shape[1],
                    height=a.shape[0], count=1, dtype="uint16", nodata=65535, compress="deflate")
    with rasterio.open(out / "hwsd2_smu_aoi.tif", "w", **prof) as dst:
        dst.write(a, 1)
    from access_parser import AccessParser
    db = AccessParser(str(out / "db" / "HWSD2.mdb"))
    smu = pd.DataFrame(db.parse_table("HWSD2_SMU"))
    lay = pd.DataFrame(db.parse_table("HWSD2_LAYERS"))
    ids = set(int(v) for v in np.unique(a))
    smu[smu.HWSD2_SMU_ID.isin(ids)].to_csv(out / "hwsd2_smu_aoi.csv", index=False)
    lay[lay.HWSD2_SMU_ID.isin(ids)].to_csv(out / "hwsd2_layers_aoi.csv", index=False)
    s = smu.set_index("HWSD2_SMU_ID")
    for k, n in zip(*np.unique(a, return_counts=True)):
        if k in s.index:
            log(f"  SMU {k}: {s.loc[k, 'WRB4']:<6} {s.loc[k, 'WRB2']}  {n} cells (~1 km)")


# ---------------------------------------------------------------- WoSIS measured profiles (ISRIC WFS)
WOSIS_PROPS = {"phaq": "pH (water)", "orgc": "organic carbon g/kg", "clay": "clay %", "sand": "sand %",
               "silt": "silt %", "elco20": "EC 1:2 dS/m", "elcosp": "EC paste dS/m", "nitkjd": "total N g/kg",
               "cecph7": "CEC cmol/kg"}
WOSIS_BOX = (8.0, 76.0, 14.0, 80.5)   # lat/lon order for the WFS: all of Tamil Nadu + borders


def wosis(log):
    from defusedxml import ElementTree as ET
    ns = {"ms": "http://mapserver.gis.umn.edu/mapserver", "gml": "http://www.opengis.net/gml/3.2",
          "wfs": "http://www.opengis.net/wfs/2.0"}
    out = RAW / "wosis"
    out.mkdir(parents=True, exist_ok=True)
    bb = ",".join(str(v) for v in WOSIS_BOX)

    def get(layer):
        u = ("https://maps.isric.org/mapserv?map=/map/wosis_latest.map&SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature"
             f"&TYPENAMES=ms:wosis_latest_{layer}&BBOX={bb},urn:ogc:def:crs:EPSG::4326")
        r = requests.get(u, headers=UA, timeout=300)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        rows = []
        for m in root.findall("wfs:member", ns):
            f = m[0]
            row = {c.tag.split("}")[1]: (c.text or "") for c in f if c.tag.startswith("{" + ns["ms"])}
            row.pop("msGeometry", None)
            rows.append(row)
        return pd.DataFrame(rows)

    prof = get("profiles")
    prof.to_csv(out / "profiles.csv", index=False)
    log(f"  WoSIS profiles in Tamil Nadu box: {len(prof)}  positional uncertainty: "
        + ", ".join(f"{k}={v}" for k, v in prof.positional_uncertainty.replace("", "not given").value_counts().items()))
    allp = []
    for p, label in WOSIS_PROPS.items():
        df = get(p)
        if len(df):
            df["property"] = p
            allp.append(df[["profile_id", "layer_id", "upper_depth", "lower_depth", "value_avg", "property",
                            "dataset_id", "positional_uncertainty", "date"]])
        log(f"  {p:7s} {label:22s} {len(df):4d} measured layers")
    pd.concat(allp).to_csv(out / "layers.csv", index=False)


# ---------------------------------------------------------------- CHIRPS v3 annual rainfall
def chirps(log):
    out = RAW / "chirps"
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(**GDAL_ENV):
        for y in C.CHIRPS_YEARS:
            f = out / f"chirps-v3.0.{y}.tif"
            if f.exists():
                continue
            u = f"/vsicurl/https://data.chc.ucsb.edu/products/CHIRPS/v3.0/annual/global/tifs/chirps-v3.0.{y}.tif"
            arr, prof = clip_cog(u, resampling=Resampling.nearest, bbox=(B[0] - 0.1, B[1] - 0.1, B[2] + 0.1, B[3] + 0.1))
            prof.update(count=1, dtype="float32")
            with rasterio.open(f, "w", **prof) as dst:
                dst.write(arr.astype("float32"), 1)
            log(f"  {y}: mean {np.nanmean(np.where(arr < 0, np.nan, arr)):.0f} mm")


# ---------------------------------------------------------------- OpenStreetMap
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]


def osm(log):
    import geopandas as gpd
    from shapely.geometry import LineString, Point, Polygon
    s, w, n, e = C.BBOX[1], C.BBOX[0], C.BBOX[3], C.BBOX[2]
    q = f"""[out:json][timeout:180];
(
  way["highway"~"^(motorway|trunk|primary|secondary|tertiary)$"]({s},{w},{n},{e});
  node["place"~"^(city|town|village)$"]({s},{w},{n},{e});
  way["waterway"~"^(river|stream)$"]({s},{w},{n},{e});
  way["natural"="water"]({s},{w},{n},{e});
);
out geom;"""
    data = None
    for ep in OVERPASS:
        try:
            r = requests.post(ep, data={"data": q}, headers=UA, timeout=240)
            if r.status_code == 200:
                data = r.json()
                log(f"  Overpass: {ep}")
                break
            log(f"  {ep}: HTTP {r.status_code}")
        except Exception as ex:  # noqa: BLE001
            log(f"  {ep}: {type(ex).__name__}")
    if data is None:
        raise RuntimeError("all Overpass servers failed - try again later")
    roads, places, rivers, water = [], [], [], []
    for el in data["elements"]:
        t = el.get("tags", {})
        if el["type"] == "node":
            places.append(dict(name=t.get("name:en") or t.get("name", ""), place=t.get("place"),
                               population=t.get("population", ""), geometry=Point(el["lon"], el["lat"])))
            continue
        pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
        if len(pts) < 2:
            continue
        if "highway" in t:
            roads.append(dict(name=t.get("name:en") or t.get("name", ""), ref=t.get("ref", ""), highway=t["highway"], geometry=LineString(pts)))
        elif "waterway" in t:
            rivers.append(dict(name=t.get("name:en") or t.get("name", ""), waterway=t["waterway"], geometry=LineString(pts)))
        elif t.get("natural") == "water" and len(pts) >= 4 and pts[0] == pts[-1]:
            water.append(dict(name=t.get("name:en") or t.get("name", ""), geometry=Polygon(pts)))
    f = RAW / "osm" / "osm.gpkg"
    f.parent.mkdir(parents=True, exist_ok=True)
    for name, rows in (("roads", roads), ("places", places), ("rivers", rivers), ("water", water)):
        if rows:
            gpd.GeoDataFrame(rows, crs="EPSG:4326").to_file(f, layer=name, driver="GPKG")
        log(f"  {name:7s} {len(rows)} features")


# ---------------------------------------------------------------- ESA WorldCover 2021 (10 m land cover, CC-BY 4.0)
def worldcover(log):
    out = RAW / "worldcover"
    out.mkdir(parents=True, exist_ok=True)
    for lat in range(int(np.floor(B[1] / 3) * 3), int(np.floor(B[3] / 3) * 3) + 1, 3):
        for lon in range(int(np.floor(B[0] / 3) * 3), int(np.floor(B[2] / 3) * 3) + 1, 3):
            n = f"ESA_WorldCover_10m_2021_v200_N{lat:02d}E{lon:03d}_Map"
            f = out / f"{n}.tif"
            if not f.exists():
                arr, prof = clip_cog(f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/{n}.tif",
                                     resampling=Resampling.nearest)
                prof.update(count=1)
                with rasterio.open(f, "w", **prof) as dst:
                    dst.write(arr, 1)
            with rasterio.open(f) as s:
                log(f"  {n}: {s.width}x{s.height} px")


STEPS = dict(worldcover=worldcover, s2=sentinel2, landsat=landsat, dem=dem, soilgrids=soilgrids, hwsd=hwsd, wosis=wosis, chirps=chirps, osm=osm)

if __name__ == "__main__":
    want = sys.argv[1:] or list(STEPS)
    for k in want:
        log = Log(f"01_download_{k}")
        with rasterio.Env(**GDAL_ENV):
            STEPS[k](log)
        log.done()
        save_json(RAW / f"{k}_done.json", {"step": k, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
