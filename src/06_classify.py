"""Step 6 - soil classification with machine learning (Random Forest, XGBoost, SVM) + unsupervised k-means.

Labels: HWSD v2 soil units (step 5). Validation is done two ways:
  * random 70/30 split (common, but optimistic because neighbouring points are similar)
  * spatial cross-validation with 5 km blocks (GroupKFold) - the honest estimate for unseen areas
"""
from __future__ import annotations

import json
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, adjusted_rand_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from common import C, Log, load_json, read, save_json, write
from features import group_of, stack

I = C.INTERIM
R = C.OUT / "rasters"


def models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt",
                                                n_jobs=-1, random_state=C.SEED),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.7, n_jobs=-1, random_state=C.SEED, eval_metric="mlogloss"),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=C.SEED)),
    }


def metrics(y, p, labels):
    pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    return dict(overall_accuracy=float(accuracy_score(y, p)), kappa=float(cohen_kappa_score(y, p)),
                macro_f1=float(f1.mean()), precision=pr.tolist(), recall=rc.tolist(), f1=f1.tolist(), support=n.tolist(),
                confusion=confusion_matrix(y, p, labels=labels).tolist())


def main():
    log = Log("06_classify")
    meta = {int(k): v for k, v in load_json(I / "classes.json").items()}
    labels = sorted(meta)
    X3, names = stack()
    log(f"covariate stack: {len(names)} layers x {X3.shape[1]} x {X3.shape[2]} cells")
    pts = gpd.read_file(C.OUT / "vectors" / "reference.gpkg", layer="training_points")
    X = X3[:, pts.row.values, pts.col.values].T
    ok = np.isfinite(X).all(1)
    pts, X = pts[ok].reset_index(drop=True), X[ok]
    y = pts.cls.values
    groups = pts.block.values
    per = ", ".join(f"{meta[k]['name']}: {(y == k).sum()}" for k in labels)
    log(f"training points with complete covariates: {len(pts)} ({per})")
    enc = {k: i for i, k in enumerate(labels)}                      # XGBoost wants 0..n-1
    dec = np.array(labels)
    ye = np.array([enc[v] for v in y])

    results = {}
    # 1) random 70/30 split
    Xtr, Xte, ytr, yte = train_test_split(X, ye, test_size=0.3, stratify=ye, random_state=C.SEED)
    for name, m in models().items():
        t0 = time.time()
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        results.setdefault(name, {})["random_70_30"] = metrics(dec[yte], dec[p], labels)
        r = results[name]["random_70_30"]
        log(f"  [random 70/30] {name:14s} OA {r['overall_accuracy']:.3f}  kappa {r['kappa']:.3f}  macro-F1 {r['macro_f1']:.3f}  ({time.time() - t0:.1f} s)")

    # 2) spatial block cross-validation
    gkf = GroupKFold(n_splits=5)
    for name in models():
        pred = np.zeros_like(ye)
        fold_oa = []
        for tr, te in gkf.split(X, ye, groups):
            m = models()[name]
            m.fit(X[tr], ye[tr])
            pred[te] = m.predict(X[te])
            fold_oa.append(accuracy_score(ye[te], pred[te]))
        r = metrics(dec[ye], dec[pred], labels)
        r["fold_oa"] = [float(v) for v in fold_oa]
        results[name]["spatial_cv_5km_blocks"] = r
        log(f"  [spatial CV ] {name:14s} OA {r['overall_accuracy']:.3f} (folds {min(fold_oa):.2f}-{max(fold_oa):.2f})  "
            f"kappa {r['kappa']:.3f}  macro-F1 {r['macro_f1']:.3f}")

    best = max(results, key=lambda n: results[n]["spatial_cv_5km_blocks"]["macro_f1"])
    log(f"best model by spatial-CV macro-F1: {best}")

    # permutation importance of the Random Forest on the random hold-out
    rf = models()["Random Forest"].fit(Xtr, ytr)
    pi = permutation_importance(rf, Xte, yte, n_repeats=8, random_state=C.SEED, n_jobs=-1)
    imp = sorted(zip(names, pi.importances_mean.tolist()), key=lambda t: -t[1])
    log("  top covariates (permutation importance, RF): " + ", ".join(f"{n} {v:.3f}" for n, v in imp[:8]))
    grp = {}
    for n, v in imp:
        grp[group_of(n)] = grp.get(group_of(n), 0) + max(v, 0)

    # final maps: every model trained on all points, applied to every 30 m cell
    H, W = X3.shape[1:]
    flat = X3.reshape(len(names), -1).T
    valid = np.isfinite(flat).all(1)
    wc = read(I / "worldcover.tif")
    nonsoil = np.isin(wc, [50, 80]).ravel()
    maps = {}
    for name in models():
        t0 = time.time()
        m = models()[name].fit(X, ye)
        prob = np.full((flat.shape[0], len(labels)), np.nan, "float32")
        idx = np.flatnonzero(valid)
        for s in range(0, len(idx), 400_000):
            prob[idx[s:s + 400_000]] = m.predict_proba(flat[idx[s:s + 400_000]])
        cls = np.zeros(flat.shape[0], "uint8")
        cls[valid] = dec[np.nanargmax(prob[valid], 1)]
        cls[nonsoil] = 0
        maps[name] = (cls.reshape(H, W), prob.reshape(H, W, -1))
        log(f"  mapped {name}: {time.time() - t0:.0f} s")
        if name == best:
            pmax = np.nanmax(prob, 1)
            ent = -np.nansum(np.where(prob > 0, prob * np.log(prob), 0), 1) / np.log(len(labels))
            pmax[~valid | nonsoil] = np.nan
            ent[~valid | nonsoil] = np.nan
            write(R / "soil_class_probability.tif", prob.reshape(H, W, -1).transpose(2, 0, 1),
                  [f"p_{meta[k]['name']}" for k in labels])
            write(R / "soil_class_uncertainty.tif", [1 - pmax.reshape(H, W), ent.reshape(H, W)],
                  ["one_minus_max_probability", "normalised_entropy"])
    for name, (cls, _) in maps.items():
        slug = name.split(" ")[0].lower()
        write(R / f"soil_class_{slug}.tif", cls, ["soil_class"], dtype="uint8", nodata=0,
              tags={"classes": json.dumps({k: meta[k]["name"] for k in labels}), "model": name})
    final = maps[best][0]
    write(R / "soil_class_final.tif", final, ["soil_class"], dtype="uint8", nodata=0,
          tags={"classes": json.dumps({k: meta[k]["name"] for k in labels}), "model": best})
    ref = read(I / "reference_classes.tif")
    agree = {n: float(np.mean(m[0][(m[0] > 0) & (ref > 0)] == ref[(m[0] > 0) & (ref > 0)])) for n, m in maps.items()}
    pair = {}
    ks = list(maps)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = maps[ks[i]][0], maps[ks[j]][0]
            pair[f"{ks[i]} vs {ks[j]}"] = float(np.mean(a[a > 0] == b[a > 0]))
    for k, v in agree.items():
        log(f"  {k} map agrees with the 1 km HWSD map on {v * 100:.1f}% of soil cells")
    for k, v in pair.items():
        log(f"  {k}: {v * 100:.1f}% identical cells")
    area = {meta[k]["name"]: round(float((final == k).sum() * C.RES ** 2 / 1e6), 1) for k in labels}
    log("  final map area (km2): " + ", ".join(f"{k} {v}" for k, v in area.items()))

    # unsupervised: k-means on standardised covariates
    rng = np.random.default_rng(C.SEED)
    sidx = rng.choice(np.flatnonzero(valid & ~nonsoil), 200_000, replace=False)
    sc = StandardScaler().fit(flat[sidx])
    km = MiniBatchKMeans(n_clusters=6, random_state=C.SEED, n_init=5, batch_size=20_000).fit(sc.transform(flat[sidx]))
    kmap = np.zeros(flat.shape[0], "uint8")
    kmap[valid] = km.predict(sc.transform(flat[valid])) + 1
    kmap[nonsoil] = 0
    kmap = kmap.reshape(H, W)
    write(R / "kmeans_clusters.tif", kmap, ["cluster"], dtype="uint8", nodata=0)
    both = (kmap > 0) & (ref > 0)
    ari = adjusted_rand_score(ref[both][::50], kmap[both][::50])
    ct = pd.crosstab(kmap[both], ref[both], normalize="index").round(3)
    log(f"  k-means (6 clusters) vs HWSD units: adjusted Rand index {ari:.3f}")
    log("  share of each cluster falling in each HWSD class:\n" + ct.to_string())

    save_json(C.OUT / "logs" / "classification_metrics.json", dict(
        classes={k: meta[k] for k in labels}, n_points=int(len(pts)), n_blocks=int(pd.Series(groups).nunique()),
        features=names, results=results, best=best, importance=imp, importance_groups=grp,
        agreement_with_hwsd=agree, model_pair_agreement=pair, area_km2=area, kmeans_ari=float(ari),
        kmeans_crosstab=ct.to_dict()))
    log.done()


if __name__ == "__main__":
    main()
