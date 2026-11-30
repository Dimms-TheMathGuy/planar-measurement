"""PoC analysis: is the ArUco measurement + decision layer robust and does it converge?

    python analyze.py --runs runs/seed0 runs/seed1 runs/seed2 --out results
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

LABELS = ["Reliable", "Uncertain", "Retake"]
FEATURES = ["marker_side_px", "marker_area_frac", "est_jarak_m", "est_sudut_deg",
            "pnp_reproj_px", "ippe_ambiguity", "log_cond", "extrap_ratio", "blur_marker",
            "brightness_marker", "contrast_marker", "saturated_frac", "orb_kp", "orb_density",
            "used_clahe"]


def load(run):
    d = pd.read_csv(Path(run) / "photos.csv")
    d["level"] = d.groupby("target_id").jarak_rencana_m.rank(method="dense").map(
        {1: "dekat", 2: "sedang", 3: "jauh"})
    for dev in sorted(d.device.unique()):
        d[f"dev_{dev.split()[0]}"] = (d.device == dev).astype(int)
    return d


def feats(d):
    return FEATURES + [c for c in d.columns if c.startswith("dev_")]


def models():
    return {
        "Random forest": RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=3,
                                                class_weight="balanced", random_state=0),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight="balanced")),
        "Baseline (marker size only)": DecisionTreeClassifier(max_depth=2, class_weight="balanced",
                                                              random_state=0),
    }


def predict_system(model, train, test, cols):
    """Rule: marker not found -> Retake. Model decides the rest."""
    pred = pd.Series("Retake", index=test.index)
    tr, te = train[train.detected == 1], test[test.detected == 1]
    if len(te) and tr.label.nunique() > 1:
        model.fit(tr[cols], tr.label)
        pred[te.index] = model.predict(te[cols])
    return pred


def group_cv(d, model_name, group):
    cols = ["marker_side_px"] if "Baseline" in model_name else feats(d)
    pred = pd.Series(index=d.index, dtype=object)
    for g in d[group].unique():
        te, tr = d[d[group] == g], d[d[group] != g]
        pred[te.index] = predict_system(models()[model_name], tr, te, cols)
    return pred


def scores(y, p):
    danger = ((p == "Reliable") & (y == "Retake")).sum() / max((p == "Reliable").sum(), 1)
    return dict(accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"),
                reliable_but_retake=danger)


def learning_curve(d, rng, draws=40, n_test=3):
    """Fixed-size test set (3 unseen targets); train on k of the other 9."""
    targets = np.array(sorted(d.target_id.unique()))
    rows = []
    for _ in range(draws):
        perm = rng.permutation(targets)
        test_t, pool = perm[:n_test], perm[n_test:]
        te = d[d.target_id.isin(test_t)]
        for k in range(2, len(pool) + 1):
            tr = d[d.target_id.isin(pool[:k])]
            p = predict_system(models()["Random forest"], tr, te, feats(d))
            rows.append(dict(n_targets=k, n_photos=len(tr), macro_f1=f1_score(te.label, p, average="macro")))
    return pd.DataFrame(rows)


def photo_fraction_curve(d, rng, draws=20):
    """Keep all 12 targets (LOTO) but use fewer photos per target for training."""
    rows = []
    for frac in [0.25, 0.5, 0.75, 1.0]:
        for _ in range(draws if frac < 1 else 1):
            preds = pd.Series(index=d.index, dtype=object)
            for g in d.target_id.unique():
                te, tr = d[d.target_id == g], d[d.target_id != g]
                tr = tr.groupby("target_id", group_keys=False).sample(frac=frac, random_state=int(rng.integers(1e9)))
                preds[te.index] = predict_system(models()["Random forest"], tr, te, feats(d))
            rows.append(dict(photos_per_target=round(36 * frac), macro_f1=f1_score(d.label, preds, average="macro")))
    return pd.DataFrame(rows)


def error_model(d):
    """log10(relative error) explained by marker size, extrapolation, angle, blur (LOTO R^2)."""
    x = d[(d.detected == 1) & (d.rel_error > 0)].copy()
    X = pd.DataFrame({"log_marker_px": np.log10(x.marker_side_px),
                      "log_extrap": np.log10(x.extrap_ratio),
                      "sudut_deg": x.est_sudut_deg,
                      "log_blur": np.log10(x.blur_marker + 1)})
    y = np.log10(x.rel_error)
    pred = pd.Series(index=x.index, dtype=float)
    for g in x.target_id.unique():
        m = x.target_id == g
        pred[m] = LinearRegression().fit(X[~m], y[~m]).predict(X[m])
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    full = LinearRegression().fit(X, y)
    return r2, dict(zip(X.columns, full.coef_)), full.intercept_


def contact_sheet(run, d, out):
    """One photo per target with the detected marker, tapped corners and the estimate."""
    tiles = []
    pick = d[d.detected == 1].groupby("target_id").sample(1, random_state=3)
    for _, r in pick.iterrows():
        img = cv2.imread(str(Path(run) / "photos" / f"{r.photo_id}.jpg"))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        params = cv2.aruco.DetectorParameters()
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
        c, ids, _ = det.detectMarkers(gray)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(img, c, ids)
        img = cv2.resize(img, (672, 504), interpolation=cv2.INTER_AREA)
        txt = [f"{r.target_id} {r.device} | {r.cahaya}",
               f"jarak {r.est_jarak_m:.2f} m (asli {r.gt_jarak_m:.2f})  sudut {r.est_sudut_deg:.0f} (asli {r.gt_sudut_deg:.0f})",
               f"ukuran {r.est_lebar_cm:.1f} x {r.est_tinggi_cm:.1f} cm (asli {r.gt_lebar_cm:.1f} x {r.gt_tinggi_cm:.1f}) -> {r.label}"]
        cv2.rectangle(img, (0, 0), (672, 66), (0, 0, 0), -1)
        for i, t in enumerate(txt):
            cv2.putText(img, t, (6, 18 + 21 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(out / "contoh_foto.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/seed0"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    d = load(args.runs[0])
    L = []
    say = lambda s="": (L.append(s), print(s))

    # ---------------- 1. dataset
    say("# PoC: ArUco planar measurement + decision layer\n")
    say(f"Photos: {len(d)} | targets: {d.target_id.nunique()} | phones: {d.device.nunique()} | "
        f"labels: " + ", ".join(f"{k} {v}" for k, v in d.label.value_counts().items()))

    # ---------------- 2. measurement quality
    say("\n## 1. CV measurement\n")
    say(f"Marker detected: none {d['detected__none'].mean():.1%} | CLAHE always "
        f"{d['detected__always'].mean():.1%} | CLAHE as fallback {d.detected.mean():.1%}")
    det = d[d.detected == 1]
    dist_err = (det.est_jarak_m / det.gt_jarak_m - 1).abs()
    ang_err = (det.est_sudut_deg - det.gt_sudut_deg).abs()
    say(f"Distance error: median {dist_err.median():.1%}, 90th pct {dist_err.quantile(.9):.1%}")
    say(f"Angle error: median {ang_err.median():.2f} deg, 90th pct {ang_err.quantile(.9):.2f} deg")
    say(f"Size error (relative): median {det.rel_error.median():.2%}, 90th pct {det.rel_error.quantile(.9):.2%}")
    tab = det.pivot_table(index="level", columns="sudut_rencana_deg", values="rel_error",
                          aggfunc="median").reindex(["dekat", "sedang", "jauh"]) * 100
    dr = d.pivot_table(index="level", columns="sudut_rencana_deg", values="detected",
                       aggfunc="mean").reindex(["dekat", "sedang", "jauh"]) * 100
    say("\nMedian size error (%) by planned distance x angle:\n" + tab.round(2).to_string())
    say("\nDetection rate (%) by planned distance x angle:\n" + dr.round(0).to_string())
    say("\nBy phone:\n" + d.groupby("device").agg(
        detected=("detected", "mean"), median_err=("rel_error", "median")).round(4).to_string())
    r2, coef, icpt = error_model(d)
    say(f"\nError model log10(err) = {icpt:.2f} " + " ".join(f"{v:+.3f}*{k}" for k, v in coef.items()))
    say(f"Leave-one-target-out R^2 = {r2:.2f}")

    # ---------------- 3. decision layer
    say("\n## 2. Decision layer (Reliable / Uncertain / Retake)\n")
    say("Rule first: marker not found -> Retake. Model decides the rest.\n")
    res, preds = [], {}
    for name in models():
        for group, gname in [("target_id", "leave-one-target-out"), ("device", "leave-one-phone-out")]:
            p = group_cv(d, name, group)
            preds[(name, group)] = p
            res.append(dict(model=name, split=gname, **scores(d.label, p)))
    rt = pd.DataFrame(res).set_index(["model", "split"])
    say(rt.round(3).to_string())
    say("\nreliable_but_retake = share of 'Reliable' verdicts that were actually bad (>5 % error or no marker)")

    cm = confusion_matrix(d.label, preds[("Random forest", "target_id")], labels=LABELS)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Label asli"); ax.set_title("Random forest, leave-one-target-out")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=140); plt.close(fig)

    # ---------------- 4. convergence
    say("\n## 3. Convergence (does more data still help?)\n")
    lc = learning_curve(d, rng)
    lcs = lc.groupby("n_targets").macro_f1.agg(["mean", "std"])
    say("Macro-F1 on unseen targets vs number of training targets:\n" + lcs.round(3).to_string())
    pf = photo_fraction_curve(d, rng)
    pfs = pf.groupby("photos_per_target").macro_f1.agg(["mean", "std"])
    say("\nMacro-F1 (LOTO) vs photos per target used for training:\n" + pfs.round(3).to_string())
    gain = lcs["mean"].iloc[-1] - lcs["mean"].iloc[-3]
    say(f"\nGain from {lcs.index[-3]} -> {lcs.index[-1]} targets: {gain:+.3f} macro-F1")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].errorbar(lcs.index, lcs["mean"], yerr=lcs["std"], marker="o", capsize=3)
    axes[0].set_xlabel("Jumlah target untuk training"); axes[0].set_ylabel("Macro-F1 (target baru)")
    axes[0].set_title("Learning curve per target"); axes[0].grid(alpha=.3)
    axes[1].errorbar(pfs.index, pfs["mean"], yerr=pfs["std"].fillna(0), marker="o", capsize=3, color="C1")
    axes[1].set_xlabel("Foto per target untuk training"); axes[1].set_title("Learning curve per foto")
    axes[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "learning_curve.png", dpi=140); plt.close(fig)

    # ---------------- 5. seed stability
    if len(args.runs) > 1:
        say("\n## 4. Stability across independent simulations\n")
        rows = []
        for run in args.runs:
            dd = load(run)
            p = group_cv(dd, "Random forest", "target_id")
            rows.append(dict(run=Path(run).name, detected=dd.detected.mean(),
                             median_err=dd.rel_error.median(),
                             reliable=(dd.label == "Reliable").mean(), **scores(dd.label, p)))
        st = pd.DataFrame(rows).set_index("run")
        say(st.round(3).to_string())
        say("std across runs: " + ", ".join(f"{k} {v:.3f}" for k, v in st.std().items()))

    # ---------------- figures
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    axes[0].scatter(det.gt_jarak_m, det.est_jarak_m, s=8, alpha=.6)
    lim = [0, det.gt_jarak_m.max() * 1.05]
    axes[0].plot(lim, lim, "k--", lw=.8); axes[0].set_xlabel("Jarak asli (m)"); axes[0].set_ylabel("Jarak dari ArUco (m)")
    axes[1].scatter(det.gt_sudut_deg, det.est_sudut_deg, s=8, alpha=.6, color="C2")
    axes[1].plot([0, 80], [0, 80], "k--", lw=.8); axes[1].set_xlabel("Sudut asli (deg)"); axes[1].set_ylabel("Sudut dari ArUco (deg)")
    im = axes[2].imshow(tab.values, cmap="Reds")
    axes[2].set_xticks(range(tab.shape[1]), [f"{c} deg" for c in tab.columns]); axes[2].set_yticks(range(3), tab.index)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            axes[2].text(j, i, f"{tab.values[i, j]:.1f}%", ha="center", va="center")
    axes[2].set_title("Median error ukuran")
    fig.tight_layout(); fig.savefig(out / "measurement.png", dpi=140); plt.close(fig)
    if (Path(args.runs[0]) / "photos").exists():
        contact_sheet(args.runs[0], d, out)
    (out / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
