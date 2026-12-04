"""Run the GDAL / QGIS / GRASS command-line tools that ship with the free QGIS installer.

Windows : the tools are run inside QGIS's OSGeo4W environment (o4w_env.bat). QGIS is found under
          C:\\Program Files\\QGIS*, or set QGIS_BIN to its bin folder.
Linux/macOS : gdalwarp, gdaldem, gdal_translate, gdalinfo, gdalbuildvrt and qgis_process must be on PATH
          (e.g. `sudo apt install qgis qgis-plugin-grass gdal-bin`, or the QGIS.app bundle on macOS:
          export PATH="/Applications/QGIS-LTR.app/Contents/MacOS/bin:$PATH").
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path

WINDOWS = os.name == "nt"


def qgis_bin() -> Path:
    if os.environ.get("QGIS_BIN"):
        return Path(os.environ["QGIS_BIN"])
    if WINDOWS:
        found = sorted(glob.glob(r"C:\Program Files\QGIS*\bin\o4w_env.bat"))
        if not found:
            raise SystemExit("QGIS not found. Install QGIS (free) from qgis.org or set QGIS_BIN.")
        return Path(found[-1]).parent
    exe = shutil.which("qgis_process")
    if not exe:
        raise SystemExit("qgis_process not on PATH. Install QGIS (free) from qgis.org or set QGIS_BIN.")
    return Path(exe).parent


def run(args: list[str], log=None, tool: str | None = None) -> str:
    """Run a GDAL/QGIS tool. Returns stdout; raises with the tool's own error text if it fails."""
    if log:
        log("$ " + " ".join(str(a) for a in args))
    if WINDOWS:
        b = qgis_bin()
        exe = tool or args[0]
        if exe == "qgis_process":
            exe = "qgis_process-qgis-ltr.bat" if (b / "qgis_process-qgis-ltr.bat").exists() else "qgis_process-qgis.bat"
        cmdline = " ".join(f'"{a}"' if (" " in str(a) or "|" in str(a)) else str(a) for a in [exe] + list(args[1:]))
        # string form + /s: Python's list quoting (\"...\") breaks cmd.exe when the QGIS path contains spaces
        full = f'call "{b / "o4w_env.bat"}" >nul && {cmdline}'
        p = subprocess.run(f'cmd /s /c "{full}"', capture_output=True, text=True, cwd=str(b),
                           encoding="utf-8", errors="replace")
    else:
        b = qgis_bin()
        exe = str(b / args[0]) if (b / args[0]).exists() else args[0]
        p = subprocess.run([exe] + [str(a) for a in args[1:]], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"{args[0]} failed ({p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p.stdout
