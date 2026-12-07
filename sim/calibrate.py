"""Calibrate the simulator on your own reels' real results.

1. Analyse your past reels in the simulator (upload them).
2. Fill sim/calibration.csv, one row per reel, from Instagram Insights:
     video               file name as uploaded (e.g. "my_reel.mp4")
     views               plays / views
     avg_watch_seconds   "Average watch time" (optional but best)
     skip_rate           "Skip rate" in % (share who swiped away in the first 3 s, optional)
     likes, shares, saves, comments   (optional)
3. Run:  D:\\tribe_run\\env\\Scripts\\python.exe sim\\calibrate.py   [--target views|engagement]

What it fits:
- the simulated audience (swipe rates), to match your real watch times and skip rates;
- a logistic model: chance a reel beats your median (views by default), from the four sub-scores.
It prints how well it predicts reels it was not fitted on (leave-one-out), so you can see whether
the "chance" means anything yet. Fewer than 8 reels: it refuses. 20+ reels: worth trusting a bit.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))
import metrics as M  # noqa: E402

CSV = SIM / "calibration.csv"
FIELDS = ["video", "views", "avg_watch_seconds", "skip_rate", "likes", "shares", "saves", "comments"]
FEATURES = ["hook", "brain", "retention", "craft"]


def num(x):
    try:
        return float(str(x).replace(",", "").replace("%", "").strip())
    except ValueError:
        return None


def find(video):
    stem = Path(video).stem
    for name in (stem + " pad", stem, video):
        if (M.OUT / name / "report.json").exists():
            return M.OUT / name
    return None


def load_rows():
    if not CSV.exists():
        with open(CSV, "w", newline="") as f:
            csv.writer(f).writerow(FIELDS)
        print(f"Wrote an empty {CSV.name}; fill it in and run again.")
        sys.exit(0)
    rows, missing = [], []
    with open(CSV, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not (r.get("video") or "").strip():
                continue
            d = find(r["video"].strip())
            if d is None:
                missing.append(r["video"])
                continue
            rows.append({"dir": d, **{k: num(r.get(k)) for k in FIELDS if k != "video"}, "video": r["video"]})
    if missing:
        print("Not analysed yet (upload them first):", ", ".join(missing))
    return rows


def fit_audience(rows):
    """Fit swipe-rate constants so simulated watch time / 3 s hold match the real ones."""
    from scipy.optimize import minimize
    import signals as S
    data = []
    ref = M.load_reference()
    for r in rows:
        if r["avg_watch_seconds"] is None and r["skip_rate"] is None:
            continue
        rep = json.loads((r["dir"] / "report.json").read_text())
        E = np.array([x if x is not None else 0.0 for x in rep["series"]["engagement"]])
        stale = np.array(rep["series"]["stale"])
        data.append((E, stale, rep["duration"], r["avg_watch_seconds"], r["skip_rate"]))
    if len(data) < 5:
        print(f"Audience: only {len(data)} reels with watch time or skip rate; keeping the default swipe rates.")
        return None

    def sim(p, E, stale):
        early, late, ke, ks = p
        alive, out = 1.0, []
        for t in range(len(E)):
            base = early if t < 3 else late * ((t + 1) / 4) ** -0.5
            h = min(0.6, base * math.exp(-ke * max(-2, min(2, E[t])) + ks * min(8, max(0, stale[t] - 2))))
            alive *= 1 - h
            out.append(alive)
        return np.array(out)

    def loss(p):
        err = 0.0
        for E, stale, dur, watch, skip in data:
            a = sim(p, E, stale)
            if watch is not None:
                sim_watch = float(np.mean(np.r_[1.0, a][:-1] + a) / 2) * dur
                err += ((sim_watch - watch) / max(watch, 1)) ** 2
            if skip is not None:
                err += ((1 - a[min(2, len(a) - 1)]) - skip / 100) ** 2 * 4
        return err / len(data)

    x0 = [0.11, 0.035, 0.45, 0.08]
    res = minimize(loss, x0, bounds=[(0.01, 0.4), (0.002, 0.2), (0.0, 2.0), (0.0, 0.5)], method="L-BFGS-B")
    print(f"Audience fit on {len(data)} reels: error {loss(x0):.3f} -> {res.fun:.3f}")
    return dict(zip(["early", "late", "k_engage", "k_stale"], map(float, res.x)))


def fit_chance(rows, target):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneOut
    from sklearn.metrics import roc_auc_score
    y_raw = []
    for r in rows:
        if target == "engagement":
            inter = sum(r[k] or 0 for k in ("likes", "shares", "saves", "comments"))
            y_raw.append(inter / r["views"] if r["views"] else None)
        else:
            y_raw.append(r["views"])
    keep = [i for i, v in enumerate(y_raw) if v is not None]
    if len(keep) < 8:
        print(f"Chance model: need at least 8 reels with {target}, have {len(keep)}. Not fitted.")
        return None
    X = np.array([[json.loads((rows[i]["dir"] / "report.json").read_text())["features"][f] for f in FEATURES] for i in keep])
    yv = np.array([y_raw[i] for i in keep])
    y = (yv >= np.median(yv)).astype(int)
    if y.min() == y.max():
        print("All reels perform the same; nothing to learn.")
        return None
    mean, scale = X.mean(0), X.std(0) + 1e-6
    Z = (X - mean) / scale
    probs = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(Z):
        if len(set(y[tr])) < 2:
            probs[te] = y[tr].mean()
            continue
        m = LogisticRegression(C=0.5).fit(Z[tr], y[tr])
        probs[te] = m.predict_proba(Z[te])[:, 1]
    acc = float(((probs >= 0.5) == y).mean())
    auc = float(roc_auc_score(y, probs))
    m = LogisticRegression(C=0.5).fit(Z, y)
    print(f"Chance model on {len(y)} reels (hit = {target} at or above your median {np.median(yv):,.3g}):")
    print(f"  tested on reels it did not see: accuracy {acc:.0%}, AUC {auc:.2f}  (0.5 = coin flip, 1 = perfect)")
    print("  weights:", ", ".join(f"{f} {w:+.2f}" for f, w in zip(FEATURES, m.coef_[0])))
    return {"weights": dict(zip(FEATURES, map(float, m.coef_[0]))), "bias": float(m.intercept_[0]),
            "mean": dict(zip(FEATURES, map(float, mean))), "scale": dict(zip(FEATURES, map(float, scale))),
            "n": int(len(y)), "target": target, "loo_accuracy": acc, "loo_auc": auc,
            "median": float(np.median(yv)), "fitted_on": [rows[i]["video"] for i in keep]}


def main():
    target = sys.argv[sys.argv.index("--target") + 1] if "--target" in sys.argv else "views"
    rows = load_rows()
    print(f"{len(rows)} reels matched to analyses.")
    model = {}
    aud = fit_audience(rows)
    if aud:
        model["audience"] = aud
        M.CALIBRATION.write_text(json.dumps(model, indent=1))
        lib = M.library_pool(M.all_analyses())
        for d in M.all_analyses():  # retention scores change with the audience
            M.analyse(d, library=lib)
    chance = fit_chance(rows, target)
    if chance:
        model.update(chance)
    if model:
        M.CALIBRATION.write_text(json.dumps(model, indent=1))
        lib = M.library_pool(M.all_analyses())
        for d in M.all_analyses():
            M.analyse(d, library=lib)
        print("Saved", M.CALIBRATION.name, "and rescored every analysis.")


if __name__ == "__main__":
    main()
