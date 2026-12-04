"""Run the whole soil-mapping pipeline in order.

    python run_all.py              # everything (downloads are skipped if the files already exist)
    python run_all.py 06 07 08     # only some steps
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["01_download", "02_preprocess", "03_indices", "04_terrain", "05_reference", "06_classify", "07_properties",
         "08_erosion_suitability", "09_export", "qgis", "10_figures", "11_report"]


def qgis_cmd():
    """Command that runs a script with the Python that ships with QGIS (it contains the qgis.core module)."""
    sys.path.insert(0, str(HERE / "src"))
    import gistools
    if gistools.WINDOWS:
        b = gistools.qgis_bin()
        bat = b / "python-qgis-ltr.bat" if (b / "python-qgis-ltr.bat").exists() else b / "python-qgis.bat"
        return ["cmd", "/c", str(bat)]
    # Linux: system python3 has qgis.core when the qgis package is installed; macOS: set QGIS_PYTHON
    return [os.environ.get("QGIS_PYTHON", "python3")]


def main():
    want = sys.argv[1:]
    for s in STEPS:
        if want and not any(s.startswith(w) for w in want):
            continue
        print(f"\n######## {s}", flush=True)
        if s == "qgis":
            cmd = qgis_cmd() + [str(HERE / "qgis" / "make_project.py")]
        else:
            cmd = [sys.executable, "-W", "ignore", str(HERE / "src" / f"{s}.py")]
        r = subprocess.run(cmd, cwd=HERE)
        if r.returncode:
            sys.exit(f"step {s} failed ({r.returncode})")


if __name__ == "__main__":
    main()
