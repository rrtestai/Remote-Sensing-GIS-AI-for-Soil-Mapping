"""Grab images of the QGIS main window with the project loaded (QGIS renders its own window offscreen;
nothing on the desktop is captured). The command is in docs/DOCUMENTATION.md, section 9."""
import os
from pathlib import Path

from qgis.PyQt.QtCore import QTimer, QSize
from qgis.core import QgsProject
from qgis.utils import iface

OUT = Path(os.environ["SOIL_SHOT_DIR"])
OUT.mkdir(parents=True, exist_ok=True)
SHOTS = [
    ("qgis_soil_classes", ["Soil classes (XGBoost, 30 m)", "Hillshade", "Towns and villages", "Main roads", "Rivers and streams", "Study area"], "Soil classes (XGBoost, 30 m)"),
    ("qgis_satellite_points", ["Sentinel-2 L2A median, Feb-Mar 2025 (true colour)", "Training / validation points", "HWSD v2 soil units (1 km)", "Study area"], "Training / validation points"),
    ("qgis_erosion", ["Erosion susceptibility (RUSLE)", "Hillshade", "Towns and villages", "Rivers and streams", "Study area"], "Erosion susceptibility (RUSLE)"),
    ("qgis_soc", ["Organic carbon g/kg", "Hillshade", "Towns and villages", "Study area"], "Organic carbon g/kg"),
]
state = {"i": 0}
win = iface.mainWindow()
win.showNormal()
win.resize(QSize(1920, 1080))
root = QgsProject.instance().layerTreeRoot()
canvas = iface.mapCanvas()


def apply(i):
    name, visible, active = SHOTS[i]
    for node in root.findLayers():
        node.setItemVisibilityChecked(node.layer().name() in visible)
    for g in root.findGroups():
        g.setItemVisibilityChecked(True)
        g.setExpanded(any(n.layer().name() in visible for n in g.findLayers()))
    lyr = QgsProject.instance().mapLayersByName(active)[0]
    iface.setActiveLayer(lyr)
    canvas.setExtent(QgsProject.instance().mapLayersByName("Study area")[0].extent().buffered(800))
    canvas.refreshAllLayers()
    QTimer.singleShot(9000, lambda: grab(i))


def grab(i):
    win.grab().save(str(OUT / f"{SHOTS[i][0]}.png"))
    if i + 1 < len(SHOTS):
        apply(i + 1)
    else:
        (OUT / "done.txt").write_text("ok")
        QTimer.singleShot(500, lambda: os._exit(0))


QTimer.singleShot(6000, lambda: apply(0))
