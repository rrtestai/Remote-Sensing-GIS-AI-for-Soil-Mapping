"""Shared helpers: the analysis grid, raster I/O and logging."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff",
    GDAL_HTTP_MULTIRANGE="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MAX_RETRY="5",
    GDAL_HTTP_RETRY_DELAY="2",
    VSI_CACHE="TRUE",
    GDAL_HTTP_USERAGENT="soilmap-research/1.0",
)
UA = {"User-Agent": "soilmap-research/1.0"}


def grid():
    """The 30 m UTM 44N analysis grid covering the study area (snapped to whole metres)."""
    l, b, r, t = transform_bounds("EPSG:4326", C.CRS, *C.BBOX, densify_pts=41)
    l, b = np.floor(l / C.RES) * C.RES, np.floor(b / C.RES) * C.RES
    r, t = np.ceil(r / C.RES) * C.RES, np.ceil(t / C.RES) * C.RES
    w, h = int(round((r - l) / C.RES)), int(round((t - b) / C.RES))
    return dict(crs=C.CRS, transform=from_origin(l, t, C.RES, C.RES), width=w, height=h,
                bounds=(l, b, r, t))


def profile(count=1, dtype="float32", nodata=np.nan):
    g = grid()
    return dict(driver="GTiff", crs=g["crs"], transform=g["transform"], width=g["width"], height=g["height"],
                count=count, dtype=dtype, nodata=nodata, compress="deflate", predictor=2 if "int" in dtype else 3,
                tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")


def write(path: Path, arr, names=None, dtype="float32", nodata=np.nan, tags=None):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile(arr.shape[0], dtype, nodata)) as dst:
        dst.write(arr.astype(dtype))
        for i, n in enumerate(names or [], 1):
            dst.set_band_description(i, n)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})
    return path


def read(path: Path, band=None):
    """Read as float32 with the file's nodata value turned into NaN."""
    with rasterio.open(path) as src:
        if band is None:
            a = src.read().astype("float32") if src.count > 1 else src.read(1).astype("float32")
        else:
            a = src.read(band).astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            a[a == np.float32(src.nodata)] = np.nan
        return a


def band_names(path: Path):
    with rasterio.open(path) as src:
        return list(src.descriptions)


class Log:
    """Prints to the console and to outputs/logs/<step>.log (the logs are shown in the video)."""

    def __init__(self, step: str):
        self.f = open(C.OUT / "logs" / f"{step}.log", "w", encoding="utf-8")
        self.t0 = time.time()
        self(f"== {step} ==")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()

    def done(self):
        self(f"done in {time.time() - self.t0:.1f} s")
        self.f.close()


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
