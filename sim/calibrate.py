"""Calibrate the simulator on your reels' real Instagram results.

Real results come from the "Real results" box on each report (saved in sim/results.json), or from
sim/calibration.csv (columns: video, views, reach, avg_watch_seconds, skip_rate, likes, comments,
shares, saves, follows, retention). Retention is optional: "3 62, 10 40, 20 31" means 62% still
watching at 3 s, 40% at 10 s, and so on, read off Instagram's retention graph.

Run:  D:\\tribe_run\\env\\Scripts\\python.exe sim\\calibrate.py
(The simulator runs it by itself each time you save real results.)

What it fits, and how it is judged (always on reels the fit did not see: leave-one-out):
1. The simulated audience: swipe rates fitted to your real skip rates, watch times and retention
   graphs. Reported: how far off its watch time and skip rate are on unseen reels, next to how far
   off the uncalibrated defaults were.
2. Performance: does a reel beat your median views? A small regularised model on the scores.
   Reported: accuracy and AUC on unseen reels. The "chance" figure is only switched on when there
   are at least 8 reels and the unseen-reel AUC is 0.65 or more. Otherwise the simulator says so.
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
RESULTS = SIM / "results.json"
FIELDS = ["views", "rel_views", "reach", "avg_watch_seconds", "skip_rate", "likes", "comments", "shares", "saves", "follows"]
FEATURES = ["hook", "brain", "retention", "craft", "log_duration"]
PARAMS = ["early", "k_hook", "late", "k_engage", "k_stale"]
BOUNDS = [(0.02, 0.5), (0.0, 4.0), (0.005, 0.3), (0.0, 2.0), (0.0, 0.5)]
MIN_CHANCE, MIN_AUC = 8, 0.65


def num(x):
    try:
        return float(str(x).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def parse_retention(x):
    """'3 62, 10 40' or [[3, 62], [10, 40]] -> [(seconds, share 0-1)]."""
    if not x:
        return []
    if isinstance(x, str):
        pts = []
        for part in x.replace(";", ",").split(","):
            q = part.replace("s", " ").replace("%", " ").split()
            if len(q) < 2:
                continue
            t = q[0]
            if ":" in t:  # 0:20 = 20 s
                mm, _, ss = t.partition(":")
                t = None if num(mm) is None or num(ss) is None else num(mm) * 60 + num(ss)
            else:
                t = num(t)
            if t is not None and num(q[-1]) is not None:
                pts.append((t, num(q[-1])))
        x = pts
    return [(float(t), float(p) / 100 if float(p) > 1 else float(p)) for t, p in x if t is not None and p is not None]


def find(video):
    stem = Path(video).stem
    for name in (video, stem + " pad", stem):
        if (M.OUT / name / "report.json").exists():
            return M.OUT / name
    return None


def load_results():
    try:
        return json.loads(RESULTS.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def load_rows(say=print):
    rows, seen = [], set()
    for name, r in load_results().items():
        d = find(name)
        if d is None:
            say(f"  results for {name}, but no analysis found")
            continue
        rows.append({"dir": d, "video": name, **{k: num(r.get(k)) for k in FIELDS},
                     "retention": parse_retention(r.get("retention"))})
        seen.add(d)
    if CSV.exists():
        with open(CSV, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                v = (r.get("video") or "").strip()
                d = find(v) if v else None
                if d is None or d in seen:
                    continue
                rows.append({"dir": d, "video": v, **{k: num(r.get(k)) for k in FIELDS},
                             "retention": parse_retention(r.get("retention"))})
                seen.add(d)
    for r in rows:
        r["report"] = json.loads((r["dir"] / "report.json").read_text())
    return rows


# ---------------------------------------------------------------- 1. the simulated audience
def audience_data(rows):
    data = []
    for r in rows:
        if r["avg_watch_seconds"] is None and r["skip_rate"] is None and not r["retention"]:
            continue
        rep = r["report"]
        E = np.array([x if x is not None else 0.0 for x in rep["series"]["engagement"]])
        stale = np.array([x if x is not None else 0.0 for x in rep["series"]["stale"]])
        data.append({"E": E, "stale": stale, "hook01": rep["features"].get("hook01", 0.5), "dur": rep["duration"],
                     "watch": r["avg_watch_seconds"], "skip": r["skip_rate"], "ret": r["retention"], "video": r["video"]})
    return data


def predict(p, x):
    a, _ = M.simulate_audience(x["E"], x["stale"], len(x["E"]), x["hook01"], dict(zip(PARAMS, p)))
    watch = float(np.mean(np.r_[1.0, a][:-1] + a) / 2) * x["dur"]
    skip = 100 * (1 - a[min(2, len(a) - 1)])
    return a, watch, skip


def loss(p, data, prior=0.05):
    err = 0.0
    for x in data:
        a, watch, skip = predict(p, x)
        if x["watch"] is not None:
            err += ((watch - x["watch"]) / max(x["watch"], 1)) ** 2
        if x["skip"] is not None:
            err += 4 * ((skip - x["skip"]) / 100) ** 2
        for t, share in x["ret"]:
            k = min(len(a) - 1, max(0, int(round(t)) - 1))
            err += 2 * (a[k] - share) ** 2 / max(1, len(x["ret"]))
    p0 = [M.AUDIENCE_DEFAULT[k] for k in PARAMS]
    reg = sum(((pi - qi) / (hi - lo)) ** 2 for pi, qi, (lo, hi) in zip(p, p0, BOUNDS))
    return err / len(data) + prior * reg  # the prior keeps a fit on few reels near sane values


def fit(data):
    from scipy.optimize import minimize
    p0 = [M.AUDIENCE_DEFAULT[k] for k in PARAMS]
    return minimize(loss, p0, args=(data,), bounds=BOUNDS, method="L-BFGS-B").x


def errors(p, data):
    w = [abs(predict(p, x)[1] - x["watch"]) for x in data if x["watch"] is not None]
    s = [abs(predict(p, x)[2] - x["skip"]) for x in data if x["skip"] is not None]
    return (float(np.mean(w)) if w else None), (float(np.mean(s)) if s else None)


def fit_audience(rows, say=print):
    data = audience_data(rows)
    out = {"audience_n": len(data)}
    if len(data) < 3:
        say(f"Audience: {len(data)} reels with watch time, skip rate or retention. Need 3 to fit; keeping the defaults.")
        return out
    p = fit(data)
    out["audience"] = dict(zip(PARAMS, map(float, p)))
    p_def = [M.AUDIENCE_DEFAULT[k] for k in PARAMS]
    out["audience_default_error_s"], out["audience_default_skip_error"] = errors(p_def, data)
    if len(data) >= 4:  # judge it on reels it did not see
        w_err, s_err = [], []
        for i in range(len(data)):
            pi = fit(data[:i] + data[i + 1:])
            w, s = errors(pi, [data[i]])
            if w is not None:
                w_err.append(w)
            if s is not None:
                s_err.append(s)
        out["audience_loo_error_s"] = float(np.mean(w_err)) if w_err else None
        out["audience_loo_skip_error"] = float(np.mean(s_err)) if s_err else None
    f = lambda v: "n/a" if v is None else f"{v:.1f}"  # noqa: E731
    say(f"Audience fitted on {len(data)} reels. Watch time off by {f(out.get('audience_loo_error_s'))} s on unseen reels "
        f"(defaults: {f(out['audience_default_error_s'])} s); skip rate off by {f(out.get('audience_loo_skip_error'))} points "
        f"(defaults: {f(out['audience_default_skip_error'])}).")
    return out


# ---------------------------------------------------------------- 2. performance vs your median
def value(r, f):
    """A feature of a matched reel: a score (hook, brain...) or any measured metric (m_<key>)."""
    if f.startswith("m_"):
        m = next((m for m in r["report"]["metrics"] if m["key"] == f[2:]), None)
        return None if m is None else m["value"]
    return r["report"]["features"].get(f)


def target(keep):
    """Hit = beats the reels posted around it (rel_views), else beats your median views."""
    if all(r.get("rel_views") for r in keep):
        rel = np.array([r["rel_views"] for r in keep])
        return (rel >= np.median(rel)).astype(int), "views relative to the reels posted around it"
    views = np.array([r["views"] for r in keep])
    return (views >= np.median(views)).astype(int), "views"


def loo(Z, y, C):
    from sklearn.linear_model import LogisticRegression
    probs = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        if len(set(y[tr])) < 2:
            probs[i] = y[tr].mean()
            continue
        probs[i] = LogisticRegression(C=C, max_iter=2000).fit(Z[tr], y[tr]).predict_proba(Z[i:i + 1])[0, 1]
    return probs


def fit_chance(rows, say=print):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    keep = [r for r in rows if r["views"] or r.get("rel_views")]
    out = {"n": len(keep), "trusted": False}
    if len(keep) < MIN_CHANCE:
        say(f"Chance: {len(keep)} reels with views. Need {MIN_CHANCE}; no chance figure is shown until then.")
        return out
    y, what = target(keep)
    if y.min() == y.max():
        say("Chance: every reel sits on the same side of the median; nothing to learn.")
        return out
    # Two candidates: the five scores, or every measured metric (heavily regularised).
    keys = sorted({"m_" + m["key"] for m in keep[0]["report"]["metrics"] if m["value"] is not None})
    keys = [k for k in keys if all(value(r, k) is not None for r in keep) and np.std([value(r, k) for r in keep]) > 0]
    cands = {"scores": (FEATURES, 0.3), "metrics": (keys, 0.05)}
    res = {}
    for name, (feats, C) in cands.items():
        X = np.array([[value(r, f) or 0.0 for f in feats] for r in keep], float)
        mean, scale = X.mean(0), X.std(0) + 1e-6
        Z = (X - mean) / scale
        probs = loo(Z, y, C)
        res[name] = dict(feats=feats, C=C, mean=mean, scale=scale, Z=Z, probs=probs,
                         auc=float(roc_auc_score(y, probs)), acc=float(((probs >= 0.5) == y).mean()))
        say(f"  {name} model ({len(feats)} inputs): on unseen reels accuracy {res[name]['acc']:.0%}, AUC {res[name]['auc']:.2f}")
    # The bigger model must earn its place clearly; picking between two adds a little optimism.
    best = res["metrics"] if res["metrics"]["auc"] >= res["scores"]["auc"] + 0.03 else res["scores"]
    kind = "metrics" if best is res["metrics"] else "scores"
    m = LogisticRegression(C=best["C"], max_iter=2000).fit(best["Z"], y)
    trusted = best["auc"] >= MIN_AUC
    out.update(model=kind, target=what, weights=dict(zip(best["feats"], map(float, m.coef_[0]))), bias=float(m.intercept_[0]),
               mean=dict(zip(best["feats"], map(float, best["mean"]))), scale=dict(zip(best["feats"], map(float, best["scale"]))),
               loo_accuracy=best["acc"], loo_auc=best["auc"], candidates={k: {"auc": v["auc"], "accuracy": v["acc"]} for k, v in res.items()},
               median=float(np.median([r["views"] for r in keep if r["views"]] or [0])), trusted=bool(trusted),
               fitted_on=[r["video"] for r in keep],
               unseen=[{"video": r["video"], "p": float(q), "hit": int(h)} for r, q, h in zip(keep, best["probs"], y)])
    say(f"Chance on {len(y)} reels (hit = {what} in the top half): using the {kind} model, on unseen reels "
        f"accuracy {best['acc']:.0%}, AUC {best['auc']:.2f} (0.5 = coin flip). "
        + ("Good enough: the chance figure is switched on." if trusted else
           f"Not good enough (needs AUC {MIN_AUC}); the chance figure stays off."))
    return out


def fit_drivers(rows, say=print, boots=2000):
    """Which measured things separate hits from misses? Each metric on its own: AUC with a bootstrap
    95% interval. With ~45 metrics, about 2 will look 'significant' by luck alone; the report says so."""
    keep = [r for r in rows if r["views"] or r.get("rel_views")]
    if len(keep) < MIN_CHANCE:
        return {}
    y, what = target(keep)
    if y.min() == y.max():
        return {}
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    metas = {m["key"]: m for m in keep[0]["report"]["metrics"]}
    feats = ["s_" + k for k in ("brain", "retention", "craft", "total")] + ["m_" + k for k in metas]
    out = []
    for f in feats:
        xs = [r["report"]["scores"].get(f[2:]) if f.startswith("s_") else value(r, f) for r in keep]
        ok = [i for i, x in enumerate(xs) if x is not None and np.isfinite(x)]
        if len(ok) < MIN_CHANCE:
            continue
        x, yy = np.array([xs[i] for i in ok], float), y[ok]
        if yy.min() == yy.max() or np.std(x) == 0:
            continue
        auc = float(roc_auc_score(yy, x))
        bs = []
        for _ in range(boots):
            idx = rng.integers(0, len(x), len(x))
            if yy[idx].min() != yy[idx].max():
                bs.append(roc_auc_score(yy[idx], x[idx]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        meta = metas.get(f[2:], {}) if f.startswith("m_") else {}
        out.append({"key": f, "name": meta.get("name", f[2:].capitalize() + " score"), "group": meta.get("group", "Scores"),
                    "unit": meta.get("unit", ""), "auc": auc, "low": float(lo), "high": float(hi),
                    "hits": float(np.median(x[yy == 1])), "misses": float(np.median(x[yy == 0])),
                    "clear": bool(lo > 0.5 or hi < 0.5), "n": len(x)})
    out.sort(key=lambda d: -abs(d["auc"] - 0.5))
    clear = [d for d in out if d["clear"]]
    say(f"Drivers: {len(clear)} of {len(out)} measurements clearly separate hits from misses "
        f"(about {0.05 * len(out):.0f} would by luck alone).")
    for d in clear[:8]:
        say(f"  {d['name']}: hits {d['hits']:.2f} vs misses {d['misses']:.2f}, AUC {d['auc']:.2f} ({d['low']:.2f}-{d['high']:.2f})")
    return {"drivers": out, "drivers_target": what, "drivers_n": len(keep)}


def run(say=print):
    rows = load_rows(say)
    say(f"{len(rows)} reels with real results matched to analyses.")
    model = fit_audience(rows, say)
    M.CALIBRATION.write_text(json.dumps(model, indent=1), encoding="utf-8")
    if "audience" in model:  # the audience changes the retention score, which the chance model reads
        rescore(say)
        rows = load_rows(lambda *a: None)
    model.update(fit_chance(rows, say))
    model.update(fit_drivers(rows, say))
    M.CALIBRATION.write_text(json.dumps(model, indent=1), encoding="utf-8")
    rescore(say)
    return model


def rescore(say=print):
    lib = M.library_pool(M.all_analyses())
    for d in M.all_analyses():
        M.analyse(d, library=lib)
    say("Rescored every analysis.")


if __name__ == "__main__":
    run()
