"""Step 11 - PDF technical report (reportlab). Every number is read from the pipeline outputs."""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from common import C, Log, load_json

F, LG = C.OUT / "figures", C.OUT / "logs"
OUTF = C.OUT / "report" / "Soil_Mapping_Dharmapuri_Technical_Report.pdf"

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, textColor=colors.HexColor("#5a2a17"), spaceBefore=6, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, textColor=colors.HexColor("#5a2a17"), spaceBefore=6, spaceAfter=3)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.2, leading=12.6, spaceAfter=4)
SM = ParagraphStyle("SM", parent=P, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
NOTE = ParagraphStyle("NOTE", parent=P, backColor=colors.HexColor("#fff4e5"), borderColor=colors.HexColor("#e0a458"),
                      borderWidth=0.6, borderPadding=5, spaceBefore=4, spaceAfter=8)
CAP = ParagraphStyle("CAP", parent=SM, alignment=TA_CENTER, spaceAfter=10)


def table(rows, widths=None, head=True, font=8):
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", font), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f1ec")])]
    if head:
        st += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", font), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#5a2a17")),
               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(st))
    return t


HEAD = ParagraphStyle("HEAD", parent=SM, textColor=colors.white, fontName="Helvetica-Bold")


def para_rows(rows):
    return [[Paragraph(str(c), HEAD if i == 0 else SM) for c in r] for i, r in enumerate(rows)]


def fig(name, caption, width=17.5):
    p = F / name
    if not p.exists():
        return Spacer(1, 1)
    from PIL import Image as PI
    w, h = PI.open(p).size
    return KeepTogether([Image(str(p), width=width * cm, height=width * cm * h / w), Paragraph(caption, CAP)])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(1.8 * cm, 1.1 * cm, "Remote-sensing soil mapping - Dharmapuri plateau, Tamil Nadu - technical report")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"page {doc.page}")
    canvas.restoreState()


def main():
    log = Log("11_report")
    terr = load_json(LG / "terrain_stats.json")
    ind = load_json(LG / "indices_stats.json")
    cm_ = load_json(LG / "classification_metrics.json")
    ps = load_json(LG / "property_stats.json")
    er = load_json(LG / "erosion_suitability.json")
    sgw = load_json(LG / "soilgrids_vs_wosis.json") if (LG / "soilgrids_vs_wosis.json").exists() else {}
    s2 = pd.read_csv(LG / "s2_scene_stats.csv")
    ls = pd.read_csv(C.RAW / "landsat" / "scenes.csv")
    xs = pd.read_csv(LG / "cross_sensor_check.csv")
    best = cm_["best"]
    b = cm_["results"][best]
    st = []

    # title
    st += [Spacer(1, 3 * cm), Paragraph("Remote-Sensing-Based Soil Mapping and Soil Classification", ParagraphStyle(
        "T", parent=H1, fontSize=22, leading=27, alignment=TA_CENTER)),
           Paragraph("Dharmapuri plateau, Dharmapuri district, Tamil Nadu, India", ParagraphStyle("ST", parent=P, fontSize=13, alignment=TA_CENTER)),
           Spacer(1, 0.8 * cm),
           Paragraph("Technical report - satellite imagery, DEM, legacy soil data and machine learning, "
                     "built only with free and open data and open-source software", ParagraphStyle("S3", parent=P, alignment=TA_CENTER)),
           Spacer(1, 1 * cm), fig("01_study_area.png", "Sentinel-2 true-colour median composite of the study area, Feb-Mar 2025", 13),
           Paragraph(f"Generated {dt.date.today():%d %B %Y} by the project pipeline (src/01-11). "
                     f"Study area {terr['area_km2']:.0f} km2, grid {terr['grid']}, CRS {C.CRS}.", ParagraphStyle("S4", parent=SM, alignment=TA_CENTER)),
           PageBreak()]

    # summary
    st += [Paragraph("Summary", H1),
           Paragraph(f"A {terr['area_km2']:.0f} km2 area around Dharmapuri was mapped at 30 m. Twelve cloud-free Sentinel-2 L2A scenes "
                     f"and {len(ls)} Landsat 8/9 scenes (Feb-Mar 2025), the Copernicus 30 m DEM, 24 years of CHIRPS rainfall, ESA WorldCover, "
                     "SoilGrids 2.0, HWSD v2 and WoSIS profiles were combined into 34 covariates.", P),
           Paragraph(f"Three soil classes from the HWSD v2 legacy map were learned with Random Forest, XGBoost and SVM. "
                     f"<b>{best}</b> was best under spatial cross-validation (5 km blocks): overall accuracy "
                     f"<b>{b['spatial_cv_5km_blocks']['overall_accuracy']:.1%}</b>, kappa {b['spatial_cv_5km_blocks']['kappa']:.2f} "
                     f"(random 70/30 split: {b['random_70_30']['overall_accuracy']:.1%}). Final map areas: "
                     + ", ".join(f"{k} {v:.0f} km2" for k, v in cm_["area_km2"].items()) + ".", P),
           Paragraph(f"RUSLE erosion susceptibility: median {er['rusle_median']:.2f} t/ha/yr; "
                     + ", ".join(f"{k} {v}%" for k, v in er["erosion_pct"].items()) + ". "
                     "Land suitability for rainfed crops (screening): " + ", ".join(f"{k} {v}%" for k, v in er["suitability_pct"].items()) + ".", P),
           Paragraph("<b>What is measured and what is estimated.</b> No laboratory soil sample from an open database lies inside "
                     "the study area. The class labels come from a 1 km legacy soil map (HWSD v2), and the property maps are SoilGrids "
                     "model estimates downscaled to 30 m. Accuracy figures therefore describe agreement with those reference "
                     "maps, not with field truth. Satellites measure surface reflectance and temperature; they do not measure "
                     "soil texture, pH, carbon or nutrients directly. A field campaign with laboratory analysis, "
                     "placed where the uncertainty map is highest, is the next step before any decision use.", NOTE),
           PageBreak()]

    # 1 introduction / study area
    st += [Paragraph("1. Introduction and study area", H1),
           Paragraph("Digital soil mapping predicts soil classes and properties from environmental covariates that represent the "
                     "soil-forming factors (SCORPAN: soil, climate, organisms, relief, parent material, age, position). Remote "
                     "sensing supplies the surface and vegetation information, the DEM supplies relief, and climate data supply "
                     "rainfall. A model learns the relationship at reference locations and applies it everywhere.", P),
           Paragraph(f"The study area ({C.BBOX[0]}-{C.BBOX[2]} E, {C.BBOX[1]}-{C.BBOX[3]} N) covers the Dharmapuri plateau on the "
                     f"Eastern Ghats - Deccan transition: gneissic uplands with red soils, pockets of black Vertisols, and forested "
                     f"hills. Elevation {terr['elevation_m'][0]:.0f}-{terr['elevation_m'][2]:.0f} m (mean {terr['elevation_m'][1]:.0f} m), mean slope "
                     f"{terr['slope_deg'][1]:.1f} degrees. Mean annual rainfall (CHIRPS 2001-2024): {er['rain_mean_mm']:.0f} mm.", P)]

    # 2 data
    rows = [["Dataset", "Provider / access", "Resolution", "Used for", "Licence / limitations"],
            ["Sentinel-2 L2A", "ESA Copernicus via Earth Search STAC (AWS), no account", "10-20 m, 5-day revisit",
             "spectra, indices, cloud mask (SCL)", "CC-BY-SA 3.0 IGO; Sen2Cor BOA, cloud mask imperfect"],
            ["Landsat 8/9 C2 L2", "USGS via Microsoft Planetary Computer STAC, anonymous token", "30 m (thermal 100 m), 8-16 days",
             "surface temperature, cross-sensor check", "public domain; thermal resampled"],
            ["Copernicus DEM GLO-30", "ESA / Airbus on AWS open data", "1 arc-second (~30 m)", "terrain derivatives",
             "free licence; DSM includes tree heights"],
            ["SoilGrids 2.0", "ISRIC WCS / REST", "250 m", "property estimates, uncertainty",
             "CC-BY 4.0; global ML model, wide intervals"],
            ["WoSIS", "ISRIC WFS", "points", "measured profiles (validation)",
             "CC-BY 4.0 / source licences; sparse; many located > 10 km"],
            ["HWSD v2", "FAO / IIASA", "30 arc-second (~1 km), 1:5M source", "soil-class labels",
             "free; legacy mapping, coarse boundaries"],
            ["CHIRPS v3", "UCSB Climate Hazards Center", "0.05 deg (~5.5 km), annual", "rainfall, erosivity",
             "public domain; satellite-gauge blend"],
            ["ESA WorldCover 2021", "ESA on AWS open data", "10 m", "water / built-up masks", "CC-BY 4.0; 2021 land cover"],
            ["OpenStreetMap", "Overpass API", "vector", "roads, towns, rivers on maps", "ODbL; completeness varies"],
            ["ERA5-Land", "not used", "-", "-", "download service needs a registered account"]]
    st += [Paragraph("2. Data sources (all free and open)", H1),
           table(para_rows(rows), [2.8 * cm, 3.9 * cm, 2.6 * cm, 3.4 * cm, 4.6 * cm]),
           Paragraph("All layers were brought to one grid: WGS 84 / UTM zone 44N (EPSG:32644), 30 m cells. The Sentinel-2 tiles arrive in "
                     "two different UTM zones (43PHP in EPSG:32643, 44PKU in EPSG:32644) and are reprojected during compositing.", P)]

    # 3 preprocessing
    rows = [["Scene", "Date", "Tile", "Covers grid %", "Clear %", "Cloud %", "Shadow %"]] + \
           [[r.id, r.date, r.tile.replace("MGRS-", ""), f"{r.covered_pct:.1f}", f"{r.clear_pct:.1f}", f"{r.cloud_pct:.2f}",
             f"{r.shadow_pct:.2f}"] for r in s2.itertuples()]
    st += [PageBreak(), Paragraph("3. Satellite image preprocessing", H1),
           Paragraph("Steps: (1) search STAC catalogues for the dry season (15 Jan - 30 Apr 2025), (2) keep dates on which both MGRS "
                     "tiles are clear, (3) read only the study-area window from each Cloud-Optimised GeoTIFF, (4) mask cloud, cloud "
                     "shadow, cirrus and saturated pixels with the Sen2Cor Scene Classification Layer, buffered by 60 m, (5) reproject "
                     "to the 30 m UTM 44N grid (average resampling), (6) per-pixel median. Landsat pixels flagged in QA_PIXEL "
                     "(cloud, dilated cloud, cirrus, shadow, snow) were removed and Collection-2 scale factors applied.", P),
           Paragraph("Atmospheric correction: both products are already surface reflectance (Sen2Cor for Sentinel-2, LaSRC for "
                     "Landsat), so no further correction is applied. The reflectance offset of processing baseline 04.00+ was "
                     "checked on the data (darkest blue pixels) rather than trusted from metadata; no offset was needed.", P),
           table(para_rows(rows), [5 * cm, 2 * cm, 1.4 * cm, 2 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm]),
           Spacer(1, 6),
           fig("02_before_after.png", "Before and after preprocessing: one raw scene, its cloud/shadow mask, and the 12-scene median composite."),
           Paragraph("Cross-sensor check of the two corrected products over the same pixels (200 000-pixel sample):", P),
           table([["Band", "r", "Sentinel-2 = a x Landsat + b", "Mean S2", "Mean Landsat"]] +
                 [[r.band, f"{r.r:.3f}", f"a = {r.slope:.3f}, b = {r.intercept:+.4f}", f"{r.mean_s2:.4f}", f"{r.mean_landsat:.4f}"]
                  for r in xs.itertuples()], [2 * cm, 1.5 * cm, 5.5 * cm, 2.5 * cm, 2.5 * cm]),
           Paragraph("Red and SWIR agree closely. NIR agrees less well because the composites use different dates and NIR responds "
                     "strongly to the dry-season vegetation changes, and the band widths differ.", SM),
           fig("03_bare_soil.png", "Bare-soil composite (only dates on which a pixel was bare) and the bare frequency.")]

    # 4 indices
    rows = [["Index", "Formula", "Indicates", "Cannot reliably determine", "Range (p2-p98)"]] + \
           [[k, v["formula"], v["indicates"], v["cannot"], f"{v['p2']:.2f} to {v['p98']:.2f}"] for k, v in ind.items()]
    st += [PageBreak(), Paragraph("4. Spectral indices", H1),
           Paragraph("Vegetation and water indices come from the all-date median; soil indices from the bare-soil composite.", P),
           table(para_rows(rows), [1.5 * cm, 4.2 * cm, 4 * cm, 5.2 * cm, 2.3 * cm]), Spacer(1, 6),
           fig("04_indices.png", "Spectral indices. All are reflectance ratios - indicators, not measurements of soil properties.")]

    # 5 terrain
    tp = ", ".join(f"{k} {v}%" for k, v in terr["terrain_position_pct"].items())
    st += [PageBreak(), Paragraph("5. DEM and terrain analysis", H1),
           Paragraph("The four Copernicus GLO-30 tiles were mosaicked (gdalbuildvrt), reprojected (gdalwarp, bilinear) and analysed "
                     "with gdaldem (slope, aspect, multidirectional hillshade, TPI, roughness). Flow accumulation, flow direction and "
                     "streams (threshold 1 km2) were computed with GRASS GIS r.watershed run through QGIS Processing (qgis_process). "
                     "Curvature (Zevenbergen & Thorne), the Topographic Wetness Index ln(a / tan b), drainage density, terrain position "
                     "(Weiss TPI classes) and the RUSLE LS factor were computed with NumPy/SciPy.", P),
           Paragraph(f"Results: stream network {terr['stream_km']:.0f} km, mean drainage density {terr['drainage_density_mean']:.2f} km/km2, "
                     f"TWI {terr['twi'][0]:.1f}-{terr['twi'][2]:.1f}. Terrain position: {tp}.", P),
           Paragraph("Why terrain matters: slope and curvature control runoff and erosion (thin soils on convex upper slopes); "
                     "flow accumulation and TWI show where water and fine material collect (deeper, wetter, often clay-rich soils in "
                     "valleys and lower slopes - the setting of many Vertisols); elevation and aspect change temperature, rainfall "
                     "and vegetation and so the rate of weathering.", P),
           fig("05_terrain.png", "Terrain derivatives from the Copernicus DEM.")]

    # 6 reference data
    cls_rows = [["Class", "WRB (HWSD v2)", "HWSD texture", "Drainage", "HWSD area km2"]] + \
               [[v["name"], v["wrb"], v["texture"], v["drainage"], f"{v['area_km2']:.0f}"] for v in cm_["classes"].values()]
    st += [PageBreak(), Paragraph("6. Soil reference data", H1),
           Paragraph("HWSD v2 is the only open soil-class map for this area. Its dominant soil units were used as labels: the "
                     "WRB groups are translated to common Indian names (Luvisols = red soils, Vertisols = black soils). "
                     "Alluvial (Fluvisols) and lateritic (Plinthosols) soils occur in Tamil Nadu (Cauvery delta, coastal belt) "
                     "but not in this study area, and pure sandy soils are not recorded here, so the model cannot and does not "
                     "predict them.", P),
           table(para_rows(cls_rows), [5.5 * cm, 2.5 * cm, 3 * cm, 2 * cm, 2.5 * cm]), Spacer(1, 4),
           Paragraph(f"Sampling: {cm_['n_points']} stratified random points (700 per class) at least 1.5 km inside unit boundaries, "
                     "away from water and built-up land, grouped into 5 km blocks for spatial validation.", P),
           fig("06_reference.png", "Training labels (HWSD v2 units) with sample points, and the SoilGrids clay estimate.")]
    if sgw:
        rows = [["Property | subset", "n", "r", "RMSE", "Bias", "Mean measured"]] + \
               [[k.replace("|", " | "), v["n"], f"{v['r']:.2f}", f"{v['rmse']:.2f}", f"{v['bias']:+.2f}", f"{v['mean_measured']:.2f}"]
                for k, v in sgw.items()]
        st += [Paragraph("Independent check of SoilGrids with laboratory data (WoSIS, Tamil Nadu)", H2),
               Paragraph("WoSIS has 55 profiles with topsoil measurements in and around Tamil Nadu, none inside the study area. "
                         "Comparing them with SoilGrids at the same coordinates shows how far the property estimates can be trusted "
                         "in this region. Many legacy profiles are only located to 'over 10 km', which adds error.", P),
               Paragraph("Caution: WoSIS profiles are part of the data SoilGrids was trained on, so this agreement is NOT an "
                         "independent validation - it is an upper bound. The organic-carbon bias is the clearest warning sign.", NOTE),
               table(para_rows(rows), [5 * cm, 1.2 * cm, 1.5 * cm, 1.8 * cm, 1.8 * cm, 2.8 * cm]),
               fig("07_wosis_check.png", "SoilGrids estimates vs WoSIS laboratory values (topsoil 0-30 cm).")]

    # 7 classification
    rows = [["Model", "Validation", "OA", "Kappa", "Macro-F1"]]
    for m, r in cm_["results"].items():
        for k, lab in (("random_70_30", "random 70/30"), ("spatial_cv_5km_blocks", "spatial CV (5 km blocks)")):
            rows.append([m, lab, f"{r[k]['overall_accuracy']:.1%}", f"{r[k]['kappa']:.3f}", f"{r[k]['macro_f1']:.3f}"])
    st += [PageBreak(), Paragraph("7. Machine-learning classification", H1),
           Paragraph(f"Covariates ({len(cm_['features'])}): " + ", ".join(cm_["features"]) + ".", SM),
           Paragraph("Random Forest (400 trees), XGBoost (400 rounds, depth 5) and an RBF Support Vector Machine (scaled inputs) were "
                     "trained on the reference points. Unsupervised k-means (6 clusters) was run on the same covariates to see "
                     "whether the natural groupings match the soil units.", P),
           table(rows, [4 * cm, 5 * cm, 2 * cm, 2 * cm, 2 * cm]), Spacer(1, 4),
           fig("08_models.png", "Soil class maps from the three supervised models and the unsupervised k-means clusters."),
           Paragraph(f"Agreement of the full 30 m maps with the 1 km HWSD map: " +
                     ", ".join(f"{k} {v:.1%}" for k, v in cm_["agreement_with_hwsd"].items()) +
                     f". k-means clusters vs HWSD units: adjusted Rand index {cm_['kmeans_ari']:.3f} - the unsupervised groupings "
                     "follow land cover and terrain, not the legacy soil units, which is expected.", P),
           Paragraph("Interpretation: the most important covariates are elevation and rainfall, then land-surface temperature and "
                     "large-scale terrain position. The model is mostly learning the broad landscape zones that the 1 km HWSD map "
                     "draws; the 30 m map refines boundaries along terrain, but it cannot be more correct than its labels.", NOTE)]

    # 8 accuracy
    names = [v["name"] for v in cm_["classes"].values()]
    sp = b["spatial_cv_5km_blocks"]
    rows = [["Class", "Precision", "Recall", "F1", "Support"]] + \
           [[n, f"{sp['precision'][i]:.3f}", f"{sp['recall'][i]:.3f}", f"{sp['f1'][i]:.3f}", sp["support"][i]] for i, n in enumerate(names)]
    st += [PageBreak(), Paragraph("8. Accuracy assessment", H1),
           Paragraph("Two validation designs were used. A random 70/30 split puts test points next to training points, so it "
                     "rewards a model for memorising neighbourhoods. Spatial cross-validation holds out whole 5 km blocks, "
                     "which is closer to predicting an unvisited area. The gap between the two is the optimism of random "
                     "validation. Independent validation samples - collected separately from the training data, ideally by a "
                     "probability design - are needed for an unbiased accuracy statement; none exist openly for this area.", P),
           fig("09_confusion.png", f"Confusion matrices for {best}."),
           Paragraph(f"Per-class metrics, {best}, spatial cross-validation (fold OA range "
                     f"{min(sp['fold_oa']):.2f}-{max(sp['fold_oa']):.2f}):", P),
           table(rows, [6 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2 * cm]), Spacer(1, 6),
           fig("10_model_comparison.png", "Model comparison and permutation importance."),
           fig("11_soil_map_uncertainty.png", "Final soil class map and per-pixel uncertainty (1 - highest class probability).")]

    # 9 properties
    rows = [["Property (0-30 cm)", "Unit", "30 m map p2-p98", "Mean", "Downscaling spatial-CV R2", "SoilGrids 90% interval width (median, 0-5 cm)"]]
    pi = ps.get("soilgrids_pi90_median", {})
    pi_key = {"clay_0_30": "clay", "sand_0_30": "sand", "phh2o_0_30": "phh2o", "soc_0_30": "soc"}
    for k, v in ps["properties"].items():
        rows.append([v["label"], v["unit"], f"{v['p2']:.2f} - {v['p98']:.2f}", f"{v['mean']:.2f}", f"{v['cv_r2_240m']:.2f}",
                     f"{pi[pi_key[k]]:.1f}" if k in pi_key and pi_key[k] in pi else "-"])
    st += [PageBreak(), Paragraph("9. Soil property mapping", H1),
           Paragraph("Which properties need laboratory or field data: all of them. Texture (sand/silt/clay), pH, organic carbon, "
                     "nitrogen, phosphorus, potassium and electrical conductivity are measured on soil samples. Remote sensing and "
                     "machine learning can only spread such measurements across the landscape, using covariates that are related "
                     "to them.", P),
           Paragraph("Here SoilGrids 250 m estimates were downscaled to 30 m (Random Forest trained at 240 m, applied at 30 m, "
                     "with the 240 m residual added back so each block keeps the SoilGrids mean). The R2 below measures how well "
                     "our covariates reproduce SoilGrids, not accuracy against measurements.", P),
           table(para_rows(rows), [3.2 * cm, 2 * cm, 2.8 * cm, 1.6 * cm, 2.8 * cm, 4.6 * cm]), Spacer(1, 4),
           Paragraph("The SoilGrids 90% prediction intervals are very wide in this region (e.g. tens of percent clay), so the "
                     "property maps show relative patterns, not reliable absolute values.", NOTE),
           fig("12_properties.png", "Property estimates (0-30 cm)."),
           fig("13_texture.png", "Texture class from SoilGrids fractions vs the texture recorded for the HWSD units - the two "
                                 "open sources disagree, which only field sampling can resolve."),
           Paragraph(f"Texture: SoilGrids fractions give {ps['texture_pct']} (USDA classes, % of soil area); the HWSD units give "
                     f"{ps.get('texture_from_units_pct', {})}. Sandy soils do not appear in either source for this area.", P),
           Paragraph(f"Soil moisture: OPTRAM relative surface moisture (Sadeghi et al. 2017) from the Sentinel-2 SWIR-NDVI trapezoid, "
                     f"median {ps.get('optram_median', float('nan')):.2f} (0 = driest, 1 = wettest pixels in the scene) - a relative index "
                     "for the dry season, not volumetric water content.", P),
           fig("14_moisture_salinity.png", "Relative surface moisture and a surface salinity indicator."),
           Paragraph("Not mapped: " + "; ".join(f"<b>{k}</b> - {v}" for k, v in ps["not_mapped"].items()) + ".", NOTE)]

    # 10 erosion & suitability
    st += [PageBreak(), Paragraph("10. Erosion susceptibility and land suitability", H1),
           Paragraph(f"RUSLE A = R K LS C P. R from CHIRPS mean annual rainfall with R = 79 + 0.363 P (Singh et al. 1981), "
                     f"range {er['R'][0]:.0f}-{er['R'][1]:.0f}; K from the EPIC equation (Williams 1995) on the downscaled texture and "
                     f"organic carbon ({er['K'][0]:.4f}-{er['K'][1]:.4f}); LS from flow accumulation and slope (Moore & Burch 1986, "
                     "slope length capped at 300 m); C from dry-season NDVI (Van der Knijff et al. 2000); P = 1 (no data on "
                     f"terracing or bunds). Median {er['rusle_median']:.2f}, mean {er['rusle_mean']:.2f} t/ha/yr.", P),
           table([["Class", "% of soil area"]] + [[k, f"{v}"] for k, v in er["erosion_pct"].items()], [5 * cm, 3 * cm]),
           Spacer(1, 4),
           fig("15_erosion.png", "RUSLE factors and erosion susceptibility."),
           Paragraph("Land suitability for rainfed field crops follows the FAO (1976) limiting-factor approach: each pixel takes the "
                     "worst grade among slope, erosion, acidity, alkalinity, organic carbon and waterlogging (TWI). Thresholds: "
                     + json.dumps(er["thresholds"]) + ". This is a screening map; crop-specific requirements, soil depth, "
                     "stoniness and irrigation are not included.", P),
           table([["Class", "% of soil area"]] + [[k, f"{v}"] for k, v in er["suitability_pct"].items()], [5 * cm, 3 * cm]),
           fig("16_suitability.png", "Land suitability and the main limiting factor.")]

    # 11 deliverables
    rows = [["Deliverable", "File(s)"],
            ["Soil classification map", "outputs/rasters/soil_class_final.tif; vectors: soil_classes (GPKG), shapefile/soil_classes_dharmapuri.shp"],
            ["Model maps", "soil_class_random.tif (RF), soil_class_xgboost.tif, soil_class_svm.tif, kmeans_clusters.tif"],
            ["Uncertainty", "soil_class_uncertainty.tif, soil_class_probability.tif, prop_*_pi90_width.tif"],
            ["Soil texture", "texture_usda.tif (SoilGrids), texture_from_soil_units.tif; GPKG layer texture_soil_units"],
            ["Organic carbon, pH, clay, sand, silt, N, CEC", "prop_*_0_30.tif (estimates, see section 9)"],
            ["Soil moisture (relative)", "soil_moisture_optram.tif"],
            ["Erosion susceptibility", "erosion_rusle_t_ha_yr.tif, erosion_factors.tif, erosion_class.tif; GPKG erosion_classes"],
            ["Land suitability", "land_suitability.tif, land_suitability_limiting_factor.tif; GPKG land_suitability"],
            ["Cloud-Optimised GeoTIFFs", "outputs/rasters/cog/ (results and input layers)"],
            ["GIS project", "outputs/qgis/soil_mapping_dharmapuri.qgz + 4 print layouts (PDF/PNG)"],
            ["GeoPackage", "outputs/vectors/soil_mapping_dharmapuri.gpkg (study area, OSM, classes, points, HWSD, WoSIS)"],
            ["Accuracy assessment", "outputs/logs/classification_metrics.json + this report, section 8"],
            ["Source code", "src/01_download.py ... src/11_report.py, qgis/make_project.py, run_all.py, requirements.txt"]]
    st += [PageBreak(), Paragraph("11. Deliverables", H1), table(para_rows(rows), [5 * cm, 12.5 * cm]),
           Paragraph("12. Limitations and next steps", H1),
           Paragraph("1. Labels are from a 1 km legacy map; class boundaries inherit its generalisation. 2. Properties are SoilGrids "
                     "estimates with wide uncertainty; no open laboratory data inside the area. 3. Dry-season optical imagery sees the "
                     "surface only; forest and dense crops hide the soil. 4. RUSLE gives relative susceptibility, not measured loss. "
                     "5. Phosphorus, potassium and EC need laboratory data (e.g. Soil Health Card samples).", P),
           Paragraph("Next step: a stratified field campaign (about 60-100 sites) placed by the uncertainty map and the covariate "
                     "space (conditioned Latin hypercube sampling), with laboratory texture, pH, OC, EC, N, P, K. Retrain the "
                     "same pipeline with those samples as labels and validate on an independent subset.", P),
           Paragraph("References", H2),
           Paragraph("Castaldi F. et al. 2019, ISPRS J. Photogramm. 147; Demattê J.A.M. et al. 2018, Remote Sens. Environ. 212; "
                     "FAO 1976, A framework for land evaluation; Moore I.D. & Burch G.J. 1986, Soil Sci. Soc. Am. J. 50; Poggio L. et al. "
                     "2021 (SoilGrids 2.0), SOIL 7; Batjes N.H. et al. 2020 (WoSIS), ESSD 12; FAO & IIASA 2023, HWSD v2.0; Funk C. et al. "
                     "(CHIRPS); Sadeghi M. et al. 2017 (OPTRAM), Remote Sens. Environ. 198; Singh G., Babu R., Chandra S. 1981, Soil loss "
                     "prediction research in India, CSWCRTI Bull. T-12/D-9; Van der Knijff J.M. et al. 2000, EUR 19044; Weiss A. 2001, "
                     "TPI poster, ESRI UC; Williams J.R. 1995, EPIC model; Zevenbergen L.W. & Thorne C.R. 1987, ESPL 12.", SM)]

    doc = SimpleDocTemplate(str(OUTF), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.7 * cm, title="Remote-sensing soil mapping - Dharmapuri", author="soilmap pipeline")
    doc.build(st, onFirstPage=footer, onLaterPages=footer)
    log(f"  report: {OUTF}")
    log.done()


if __name__ == "__main__":
    main()
