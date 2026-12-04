"""Build the QGIS project (.qgz) with styled layers and print layouts, then export the layouts.

Run with the Python that ships with QGIS (no GUI needed):
    "C:\\Program Files\\QGIS 3.44.15\\bin\\python-qgis-ltr.bat" qgis\\make_project.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
for _fd in (r"C:\Windows\Fonts", "/usr/share/fonts", "/System/Library/Fonts"):
    if os.path.isdir(_fd):                                        # offscreen Qt has no font database otherwise
        os.environ.setdefault("QT_QPA_FONTDIR", _fd)              # (text would render as black boxes)
        break
os.environ["OGR_SQLITE_JOURNAL"] = "DELETE"                       # no WAL files next to the GeoPackage
from qgis.core import (  # noqa: E402
    QgsApplication, QgsProject, QgsRasterLayer, QgsVectorLayer, QgsCoordinateReferenceSystem,
    QgsPalettedRasterRenderer, QgsSingleBandPseudoColorRenderer, QgsRasterShader, QgsColorRampShader,
    QgsMultiBandColorRenderer, QgsContrastEnhancement, QgsRasterMinMaxOrigin, QgsRectangle,
    QgsPrintLayout, QgsLayoutItemMap, QgsLayoutItemLegend, QgsLayoutItemScaleBar, QgsLayoutItemLabel,
    QgsLayoutItemPicture, QgsLayoutPoint, QgsLayoutSize, QgsUnitTypes, QgsLayoutExporter, QgsLayerTreeGroup,
    QgsSingleSymbolRenderer, QgsFillSymbol, QgsLineSymbol, QgsMarkerSymbol, QgsCategorizedSymbolRenderer,
    QgsRendererCategory, QgsPalLayerSettings, QgsVectorLayerSimpleLabeling, QgsTextFormat, QgsTextBufferSettings,
    QgsLayoutItemMapGrid, QgsLegendStyle,
)
from qgis.PyQt.QtGui import QColor, QFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
R = OUT / "rasters"
I = ROOT / "data" / "interim"
GPKG = OUT / "vectors" / "soil_mapping_dharmapuri.gpkg"
QDIR = OUT / "qgis"
QDIR.mkdir(parents=True, exist_ok=True)
STY = json.loads((OUT / "styles.json").read_text(encoding="utf-8"))

app = QgsApplication([], False)
app.setPrefixPath(os.environ.get("QGIS_PREFIX_PATH", ""), True)
app.initQgis()
from qgis.core import QgsSettings  # noqa: E402
QgsSettings().setValue("qgis/walForSqlite3", False)
proj = QgsProject.instance()
proj.setCrs(QgsCoordinateReferenceSystem("EPSG:32644"))
proj.setTitle("Remote-sensing soil mapping - Dharmapuri, Tamil Nadu")
root = proj.layerTreeRoot()
groups = {}


def group(name):
    if name not in groups:
        groups[name] = root.addGroup(name)
    return groups[name]


def add(layer, grp, visible=False):
    if not layer.isValid():
        raise SystemExit(f"invalid layer {layer.name()} {layer.source()}")
    proj.addMapLayer(layer, False)
    node = group(grp).addLayer(layer)
    node.setItemVisibilityChecked(visible)
    return layer


def paletted(path, name, key, grp, visible=False, opacity=1.0):
    lyr = QgsRasterLayer(str(path), name)
    st = STY[key]
    classes = [QgsPalettedRasterRenderer.Class(int(k), QColor(st["colors"][k]), st["names"][k])
               for k in st["colors"] if k in st["names"]]
    lyr.setRenderer(QgsPalettedRasterRenderer(lyr.dataProvider(), 1, classes))
    lyr.renderer().setOpacity(opacity)
    return add(lyr, grp, visible)


def ramp(path, name, stops, grp, band=1, visible=False, label_fmt="{:.2f}"):
    lyr = QgsRasterLayer(str(path), name)
    items = [QgsColorRampShader.ColorRampItem(v, QColor(c), label_fmt.format(v)) for v, c in stops]
    fn = QgsColorRampShader(stops[0][0], stops[-1][0])
    fn.setColorRampType(QgsColorRampShader.Interpolated)
    fn.setColorRampItemList(items)
    sh = QgsRasterShader()
    sh.setRasterShaderFunction(fn)
    lyr.setRenderer(QgsSingleBandPseudoColorRenderer(lyr.dataProvider(), band, sh))
    return add(lyr, grp, visible)


# ---------------- context
ctx = "Context (OpenStreetMap)"
places = add(QgsVectorLayer(f"{GPKG}|layername=osm_places", "Towns and villages", "ogr"), ctx, True)
sym = QgsMarkerSymbol.createSimple({"name": "circle", "color": "#ffffff", "outline_color": "#222222", "size": "1.6"})
places.setRenderer(QgsSingleSymbolRenderer(sym))
pl = QgsPalLayerSettings()
pl.fieldName = "name"
pl.enabled = True
tf = QgsTextFormat()
tf.setFont(QFont("Arial", 8))
tf.setSize(8)
buf = QgsTextBufferSettings()
buf.setEnabled(True)
buf.setSize(0.8)
tf.setBuffer(buf)
pl.setFormat(tf)
places.setLabeling(QgsVectorLayerSimpleLabeling(pl))
places.setLabelsEnabled(True)
places.setSubsetString("\"place\" = 'town' OR \"place\" = 'city'")
roads = add(QgsVectorLayer(f"{GPKG}|layername=osm_roads", "Main roads", "ogr"), ctx, True)
roads.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple({"color": "#555555", "width": "0.25"})))
roads.setSubsetString("\"highway\" IN ('motorway','trunk','primary')")
rivers = add(QgsVectorLayer(f"{GPKG}|layername=osm_rivers", "Rivers and streams", "ogr"), ctx, True)
rivers.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple({"color": "#2b7bba", "width": "0.35"})))
aoi = add(QgsVectorLayer(f"{GPKG}|layername=study_area", "Study area", "ogr"), ctx, True)
aoi.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": "#000000", "outline_width": "0.6"})))

# ---------------- reference
ref = "Reference data"
pts = add(QgsVectorLayer(f"{GPKG}|layername=training_points", "Training / validation points", "ogr"), ref)
cats = []
for k, c in STY["soil_class"]["colors"].items():
    s = QgsMarkerSymbol.createSimple({"name": "circle", "color": c, "outline_color": "#ffffff", "size": "1.4"})
    cats.append(QgsRendererCategory(int(k), s, STY["soil_class"]["names"][k]))
pts.setRenderer(QgsCategorizedSymbolRenderer("cls", cats))
hw = add(QgsVectorLayer(f"{GPKG}|layername=hwsd2_soil_units", "HWSD v2 soil units (1 km)", "ogr"), ref)
hw.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": "#1f1f1f", "outline_width": "0.5", "outline_style": "dash"})))

# ---------------- results
res = "Results"
soil = paletted(R / "soil_class_final.tif", "Soil classes (XGBoost, 30 m)", "soil_class", res, True, 0.85)
paletted(R / "texture_from_soil_units.tif", "Soil texture (USDA, from soil units)", "texture", res)
paletted(R / "erosion_class.tif", "Erosion susceptibility (RUSLE)", "erosion_class", res)
paletted(R / "land_suitability.tif", "Land suitability - rainfed crops", "land_suitability", res)
unc = ramp(R / "soil_class_uncertainty.tif", "Classification uncertainty (1 - max prob.)",
           [(0, "#f7fcf5"), (0.25, "#a1d99b"), (0.5, "#fd8d3c"), (0.67, "#bd0026")], res)

prp = "Soil properties 0-30 cm (estimates)"
ramp(R / "prop_soc_0_30.tif", "Organic carbon g/kg", [(10, "#fff7bc"), (15, "#fec44f"), (20, "#d95f0e"), (26, "#662506")], prp, label_fmt="{:.0f}")
ramp(R / "prop_phh2o_0_30.tif", "pH (H2O)", [(6.3, "#d7191c"), (6.6, "#fdae61"), (6.8, "#ffffbf"), (7.1, "#2c7bb6")], prp, label_fmt="{:.1f}")
ramp(R / "prop_clay_0_30.tif", "Clay %", [(30, "#f6e8c3"), (33, "#dfc27d"), (35, "#bf812d"), (37.5, "#8c510a")], prp, label_fmt="{:.0f}")
ramp(R / "soil_moisture_optram.tif", "Relative surface moisture (OPTRAM)", [(0, "#8c510a"), (0.3, "#f6e8c3"), (0.6, "#5ab4ac"), (1, "#01665e")], prp)

ter = "Terrain (Copernicus DEM)"
hs = add(QgsRasterLayer(str(I / "hillshade.tif"), "Hillshade"), ter, True)
ramp(I / "dem.tif", "Elevation m", [(270, "#1a9641"), (450, "#a6d96a"), (650, "#ffffbf"), (900, "#fdae61"), (1290, "#a6611a")], ter, label_fmt="{:.0f}")
ramp(I / "slope.tif", "Slope degrees", [(0, "#ffffcc"), (5, "#a1dab4"), (15, "#41b6c4"), (30, "#225ea8")], ter, label_fmt="{:.0f}")

img = "Satellite imagery"
s2 = QgsRasterLayer(str(I / "s2_median.tif"), "Sentinel-2 L2A median, Feb-Mar 2025 (true colour)")
rend = QgsMultiBandColorRenderer(s2.dataProvider(), 3, 2, 1)
for setter, b in ((rend.setRedContrastEnhancement, 3), (rend.setGreenContrastEnhancement, 2), (rend.setBlueContrastEnhancement, 1)):
    ce = QgsContrastEnhancement(s2.dataProvider().dataType(b))
    ce.setContrastEnhancementAlgorithm(QgsContrastEnhancement.StretchToMinimumMaximum)
    ce.setMinimumValue(0.02)
    ce.setMaximumValue(0.16)
    setter(ce)
s2.setRenderer(rend)
add(s2, img, False)
# order: context on top, imagery at the bottom
for name in [ctx, ref, res, prp, ter, img]:
    node = root.findGroup(name)
    clone = node.clone()
    root.addChildNode(clone)
    root.removeChildNode(node)
    groups[name] = clone

extent = QgsRasterLayer(str(R / "soil_class_final.tif"), "tmp").extent()
extent.grow(500)
print("map extent", extent.toString(0))


def layout(name, title, layers, legend_title, subtitle, out_name):
    lay = QgsPrintLayout(proj)
    lay.initializeDefaults()
    lay.setName(name)
    pc = lay.pageCollection()
    pc.page(0).setPageSize("A4", 1)   # landscape
    m = QgsLayoutItemMap(lay)
    m.attemptMove(QgsLayoutPoint(20, 24, QgsUnitTypes.LayoutMillimeters))
    m.attemptResize(QgsLayoutSize(178, 172, QgsUnitTypes.LayoutMillimeters))
    m.setCrs(QgsCoordinateReferenceSystem("EPSG:32644"))
    m.setLayers(layers)
    m.setKeepLayerSet(True)
    m.zoomToExtent(extent)
    m.setFrameEnabled(True)
    grid = QgsLayoutItemMapGrid("UTM grid", m)
    grid.setIntervalX(10000)
    grid.setIntervalY(10000)
    grid.setAnnotationEnabled(True)
    grid.setAnnotationPrecision(0)
    grid.setGridLineColor(QColor(0, 0, 0, 60))
    grid.setAnnotationFontColor(QColor("#333333"))
    grid.setAnnotationDisplay(QgsLayoutItemMapGrid.HideAll, QgsLayoutItemMapGrid.Right)
    grid.setAnnotationDisplay(QgsLayoutItemMapGrid.HideAll, QgsLayoutItemMapGrid.Top)
    m.grids().addGrid(grid)
    lay.addLayoutItem(m)
    t = QgsLayoutItemLabel(lay)
    t.setText(title)
    t.setFont(QFont("Arial", 18, QFont.Bold))
    t.attemptMove(QgsLayoutPoint(8, 6, QgsUnitTypes.LayoutMillimeters))
    t.attemptResize(QgsLayoutSize(280, 10, QgsUnitTypes.LayoutMillimeters))
    lay.addLayoutItem(t)
    st = QgsLayoutItemLabel(lay)
    st.setText(subtitle)
    st.setFont(QFont("Arial", 9))
    st.attemptMove(QgsLayoutPoint(8, 15, QgsUnitTypes.LayoutMillimeters))
    st.attemptResize(QgsLayoutSize(280, 6, QgsUnitTypes.LayoutMillimeters))
    lay.addLayoutItem(st)
    lg = QgsLayoutItemLegend(lay)
    lg.setTitle(legend_title)
    lg.setLinkedMap(m)
    lg.setAutoUpdateModel(False)
    lroot = lg.model().rootGroup()
    lroot.removeAllChildren()
    from qgis.core import QgsMapLayerLegendUtils
    for L in layers:
        if L.name() not in ("Hillshade",):
            node = lroot.addLayer(L)
            if isinstance(L, QgsRasterLayer):   # drop the "Band 1: ..." caption row of raster legends
                nodes = lg.model().layerLegendNodes(node)
                keep = [i for i, n in enumerate(nodes) if not str(n.data(0)).startswith("Band ")]
                QgsMapLayerLegendUtils.setLegendNodeOrder(node, keep)
                lg.model().refreshLayerLegend(node)
    lg.attemptMove(QgsLayoutPoint(204, 22, QgsUnitTypes.LayoutMillimeters))
    lg.setStyleFont(QgsLegendStyle.Title, QFont("Arial", 11, QFont.Bold))
    lay.addLayoutItem(lg)
    sb = QgsLayoutItemScaleBar(lay)
    sb.setStyle("Single Box")
    sb.setLinkedMap(m)
    sb.setUnits(QgsUnitTypes.DistanceKilometers)
    sb.setNumberOfSegments(4)
    sb.setNumberOfSegmentsLeft(0)
    sb.setUnitsPerSegment(5)
    sb.setUnitLabel("km")
    sb.attemptMove(QgsLayoutPoint(204, 168, QgsUnitTypes.LayoutMillimeters))
    lay.addLayoutItem(sb)
    na = QgsLayoutItemPicture(lay)
    na.setPicturePath(str(Path(QgsApplication.svgPaths()[0]) / "arrows" / "NorthArrow_02.svg"))
    na.attemptMove(QgsLayoutPoint(270, 150, QgsUnitTypes.LayoutMillimeters))
    na.attemptResize(QgsLayoutSize(14, 18, QgsUnitTypes.LayoutMillimeters))
    lay.addLayoutItem(na)
    cr = QgsLayoutItemLabel(lay)
    cr.setText("CRS: WGS 84 / UTM zone 44N (EPSG:32644). Data: Copernicus Sentinel-2 & DEM (ESA), Landsat (USGS), "
               "HWSD v2 (FAO/IIASA), SoilGrids & WoSIS (ISRIC), CHIRPS (UCSB), WorldCover (ESA), OpenStreetMap contributors.")
    cr.setFont(QFont("Arial", 7))
    cr.attemptMove(QgsLayoutPoint(204, 184, QgsUnitTypes.LayoutMillimeters))
    cr.attemptResize(QgsLayoutSize(85, 20, QgsUnitTypes.LayoutMillimeters))
    lay.addLayoutItem(cr)
    proj.layoutManager().addLayout(lay)
    ex = QgsLayoutExporter(lay)
    ex.exportToPdf(str(QDIR / f"{out_name}.pdf"), QgsLayoutExporter.PdfExportSettings())
    ims = QgsLayoutExporter.ImageExportSettings()
    ims.dpi = 200
    ex.exportToImage(str(QDIR / f"{out_name}.png"), ims)
    print("exported layout", out_name)


L = {l.name(): l for l in proj.mapLayers().values()}
ctx_layers = [L["Study area"], L["Towns and villages"], L["Main roads"], L["Rivers and streams"]]
layout("Soil classes", "Soil classification map - Dharmapuri plateau, Tamil Nadu",
       ctx_layers + [L["Soil classes (XGBoost, 30 m)"], L["Hillshade"]], "Soil class",
       "XGBoost on Sentinel-2 + Landsat + Copernicus DEM + CHIRPS covariates, trained on HWSD v2 soil units. Spatial-CV overall accuracy (vs HWSD labels) shown in the report.",
       "layout_soil_classes")
layout("Erosion", "Soil erosion susceptibility (RUSLE) - Dharmapuri plateau",
       ctx_layers + [L["Erosion susceptibility (RUSLE)"], L["Hillshade"]], "Soil loss t/ha/yr",
       "A = R x K x LS x C x P. Susceptibility estimate from open data, not measured soil loss.", "layout_erosion")
layout("Suitability", "Land suitability for rainfed crops (screening) - Dharmapuri plateau",
       ctx_layers + [L["Land suitability - rainfed crops"], L["Hillshade"]], "Suitability class",
       "FAO limiting-factor approach: slope, erosion, pH, organic carbon, waterlogging (TWI).", "layout_suitability")
layout("Uncertainty", "Soil classification uncertainty - Dharmapuri plateau",
       ctx_layers + [L["Classification uncertainty (1 - max prob.)"], L["Hillshade"]], "1 - max. class probability",
       "Higher values = the model is less sure. Field samples are most useful here.", "layout_uncertainty")
proj.setPresetHomePath(str(QDIR))
proj.writeEntryBool("Paths", "/Absolute", False)
ok = proj.write(str(QDIR / "soil_mapping_dharmapuri.qgz"))
print("project saved", ok, QDIR / "soil_mapping_dharmapuri.qgz")
app.exitQgis()
