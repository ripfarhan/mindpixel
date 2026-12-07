"""Second-by-second signals for one analysed video.

Brain signals come from the TRIBE v2 prediction (preds.npy). Media signals are measured directly
from the video file: cuts, motion, brightness, colour, loudness, beats. Nothing here is a guess
about people; the guessing happens in metrics.py, on top of these signals.
"""
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np

FF = imageio_ffmpeg.get_ffmpeg_exe()
YEO_DIR = Path(r"D:\tribe_run\atlas_yeo")

# Yeo et al. 2011, 7 resting-state networks, on the same fsaverage5 surface TRIBE predicts on.
NETWORKS = {
    1: ("visual", "Visual"),
    2: ("somatomotor", "Sound & body"),       # includes auditory cortex
    3: ("dorsal_attention", "Focused attention"),
    4: ("salience", "Salience"),               # ventral attention: "this matters, look"
    5: ("limbic", "Limbic"),
    6: ("control", "Thinking & control"),       # frontoparietal
    7: ("default", "Mind wandering"),          # default mode
}
# Smaller areas from the Destrieux atlas (already saved per analysis in atlas.npz)
AREAS = {
    "faces": ("Faces & bodies", ["G_oc-temp_lat-fusifor", "S_oc-temp_lat"]),
    "motion": ("Motion area", ["S_oc_middle_and_Lunatus", "G_occipital_middle", "S_occipital_ant"]),
    "language": ("Speech & words", ["G_temp_sup-Lateral", "S_temporal_sup", "G_front_inf-Triangul",
                                    "G_front_inf-Opercular", "G_pariet_inf-Angular", "G_pariet_inf-Supramar"]),
    "hearing": ("Hearing", ["G_temp_sup-G_T_transv", "S_temporal_transverse", "G_temp_sup-Plan_tempo"]),
}


@lru_cache(1)
def yeo_labels():
    import nibabel as nb
    labs = [nb.freesurfer.read_annot(str(YEO_DIR / f"{h}.Yeo2011_7Networks_N1000.annot"))[0] for h in ("lh", "rh")]
    return np.concatenate(labs)


def brain_signals(preds, atlas):
    """dict name -> (n_seconds,) mean predicted activity in that network or area."""
    yeo = yeo_labels()
    assert len(yeo) == preds.shape[1], "TRIBE output is not on fsaverage5"
    out = {key: preds[:, yeo == k].mean(axis=1) for k, (key, _) in NETWORKS.items()}
    names = [str(x) for x in atlas["names"]]
    for key, (_, regions) in AREAS.items():
        mask = np.isin(atlas["labels"], [names.index(r) for r in regions])
        out[key] = preds[:, mask].mean(axis=1)
    out["strength"] = np.abs(preds).mean(axis=1)
    # how different this second's whole-brain pattern is from the previous one (novelty)
    step = np.r_[0.0, np.linalg.norm(np.diff(preds, axis=0), axis=1)]
    out["change"] = step / np.sqrt(preds.shape[1])
    return out


# ---------------------------------------------------------------- video
def probe(path):
    """duration, fps, width, height, has_audio from ffmpeg's banner."""
    r = subprocess.run([FF, "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace")
    txt = r.stderr
    import re
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", txt)
    vs = re.search(r"Stream.*Video:.*?(\d{2,5})x(\d{2,5})", txt)
    fps = re.search(r"([\d.]+) fps", txt)
    rot = re.search(r"rotate\s*:\s*(-?\d+)|displaymatrix: rotation of (-?[\d.]+)", txt)
    w, h = (int(vs.group(1)), int(vs.group(2))) if vs else (0, 0)
    if rot and abs(float(rot.group(1) or rot.group(2))) % 180 == 90:
        w, h = h, w
    return {"duration": (int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3))) if dur else 0.0,
            "fps": float(fps.group(1)) if fps else 0.0, "width": w, "height": h,
            "has_audio": "Audio:" in txt}


def video_frames(path, fps=10, width=128):
    """Low-resolution RGB frames at a fixed rate. Returns (frames uint8 [n,h,w,3], times)."""
    gen = imageio_ffmpeg.read_frames(str(path), output_params=["-vf", f"fps={fps},scale={width}:-2"])
    next(gen)
    frames = []
    for buf in gen:
        a = np.frombuffer(buf, np.uint8)
        frames.append(a.reshape(-1, width, 3))
    gen.close()
    f = np.stack(frames) if frames else np.zeros((0, 2, width, 3), np.uint8)
    return f, (np.arange(len(f)) + 0.5) / fps


def video_signals(path, fps=10):
    f, t = video_frames(path, fps)
    x = f.astype(np.float32)
    gray = x @ np.array([0.299, 0.587, 0.114], np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b  # Hasler & Suesstrunk colourfulness
    colourful = (np.sqrt(rg.std((1, 2)) ** 2 + yb.std((1, 2)) ** 2)
                 + 0.3 * np.sqrt(rg.mean((1, 2)) ** 2 + yb.mean((1, 2)) ** 2))
    mx, mn = x.max(-1), x.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0).mean((1, 2))
    q = (f // 64).astype(np.int32)  # 4x4x4 colour histogram per frame
    idx = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    hist = np.stack([np.bincount(i.ravel(), minlength=64) for i in idx]).astype(np.float32)
    hist /= hist.sum(1, keepdims=True)
    hdiff = np.r_[0, 0.5 * np.abs(np.diff(hist, axis=0)).sum(1)]
    pdiff = np.r_[0, np.abs(np.diff(gray, axis=0)).mean((1, 2)) / 255]
    # a cut: colour histogram jumps AND pixels jump, well above the local level
    from scipy.ndimage import median_filter
    local = median_filter(hdiff, size=21, mode="nearest")
    cut = (hdiff > 0.28) & (hdiff > local * 3 + 0.08) & (pdiff > 0.06)
    cut[0] = False
    for i in np.flatnonzero(cut):  # one cut per transition, not two frames in a row
        if i > 0 and cut[i - 1]:
            cut[i] = False
    motion = np.where(cut, np.nan, pdiff)
    return {"t": t, "brightness": gray.mean((1, 2)) / 255, "contrast": gray.std((1, 2)) / 255,
            "colourfulness": colourful / 255, "saturation": sat, "motion": motion,
            "cut_times": t[cut] - 0.5 / fps, "frames": f, "first_frame": f[0] if len(f) else None,
            "last_frame": f[-1] if len(f) else None, "hist_first": hist[0] if len(f) else None,
            "hist_last": hist[-1] if len(f) else None}


# ---------------------------------------------------------------- audio
def audio_signals(path, sr=16000):
    r = subprocess.run([FF, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                       capture_output=True)
    y = np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768
    if len(y) < sr // 2:
        return None
    hop, n = 320, 1024  # 20 ms hop
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (n // 2, n // 2)), n)[::hop]
    rms = np.sqrt((frames ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    spec = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))
    logs = np.log1p(spec * 10)
    flux = np.r_[0, np.maximum(np.diff(logs, axis=0), 0).sum(1)]
    t = np.arange(len(flux)) * hop / sr
    # onsets ("hits"): sharp rises of the flux above its own slow level, at most one per 100 ms
    from scipy.ndimage import maximum_filter, uniform_filter1d
    nov = np.maximum(flux - uniform_filter1d(flux, 25), 0)  # 0.5 s high-pass
    thr = nov.mean() + 1.5 * nov.std()
    peak = (nov == maximum_filter(nov, 11)) & (nov > thr) & (db > -50)
    onsets = t[peak]
    # tempo from the autocorrelation of the high-passed envelope (60-180 BPM), strongest inner peak
    env = nov - nov.mean()
    ac = np.correlate(env, env, "full")[len(env) - 1:]
    ac /= ac[0] + 1e-9
    lags = np.arange(len(ac)) * hop / sr
    cand = [i for i in range(1, len(ac) - 1)
            if 60 / 180 <= lags[i] <= 1.0 and ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1]]
    if cand:
        i = max(cand, key=lambda j: ac[j])
        half = [j for j in cand if abs(lags[j] - lags[i] / 2) < 0.03]
        if lags[i] > 0.75 and half and ac[max(half, key=lambda j: ac[j])] > 0.8 * ac[i]:
            i = max(half, key=lambda j: ac[j])  # prefer 80-160 BPM over half tempo
        bpm, beat_strength = 60 / lags[i], float(max(ac[i], 0))
    else:
        bpm, beat_strength = 0.0, 0.0
    # spectral centroid ~ brightness of the sound
    freqs = np.fft.rfftfreq(n, 1 / sr)
    centroid = (spec * freqs).sum(1) / (spec.sum(1) + 1e-9)
    return {"t": t, "db": db, "flux": flux, "onsets": onsets, "bpm": float(bpm),
            "beat_strength": beat_strength, "centroid": centroid, "duration": len(y) / sr}


def per_second(t, values, n, how="mean"):
    """Bin a fine-grained signal into n one-second bins."""
    out = np.full(n, np.nan)
    k = np.floor(t).astype(int)
    for s in range(n):
        v = values[(k == s) & ~np.isnan(values)] if values.dtype.kind == "f" else values[k == s]
        if len(v):
            out[s] = {"mean": np.mean, "max": np.max, "sum": np.sum}[how](v)
    return out


def media_signals(path, n):
    """All media signals binned to n seconds, plus whole-video facts."""
    info = probe(path)
    vs = video_signals(path)
    sec = {k: per_second(vs["t"], vs[k], n) for k in ("brightness", "contrast", "colourfulness", "saturation", "motion")}
    cuts = vs["cut_times"]
    sec["cuts"] = np.bincount(np.floor(cuts).astype(int), minlength=n)[:n].astype(float)
    a = audio_signals(path) if info["has_audio"] else None
    facts = {"info": info, "cut_times": [round(float(c), 2) for c in cuts], "frames": vs["frames"], "frame_t": vs["t"]}
    if a is not None:
        power = 10 ** (a["db"] / 10)
        sec["loudness"] = 10 * np.log10(per_second(a["t"], power, n) + 1e-12)
        sec["silence"] = per_second(a["t"], (a["db"] < -45).astype(float), n)
        sec["onsets"] = np.bincount(np.floor(a["onsets"]).astype(int), minlength=n)[:n].astype(float)
        sec["sound_brightness"] = per_second(a["t"], a["centroid"], n)
        facts.update(bpm=a["bpm"], beat_strength=a["beat_strength"],
                     onset_times=[round(float(o), 2) for o in a["onsets"]])
        # beat lock: do the cuts fall at the same point of the beat each time? 1 = always, 0 = random.
        # Random cuts give about 1/sqrt(number of cuts).
        if len(cuts) >= 4 and a["bpm"] > 0:
            period = 60 / a["bpm"]
            phase = 2 * np.pi * (cuts % period) / period
            facts["beat_lock"] = float(np.abs(np.exp(1j * phase).mean()))
            facts["beat_lock_chance"] = float(1 / np.sqrt(len(cuts)))
    # does the end flow back into the start (good for loops/rewatches)?
    if vs["hist_first"] is not None:
        facts["loop_similarity"] = float(1 - 0.5 * np.abs(vs["hist_first"] - vs["hist_last"]).sum())
    facts["open"] = opening(vs, a, cuts)
    return sec, facts


def opening(vs, a, cuts, fps=10):
    """The first second, measured from the file at frame level. The brain model is least reliable
    here (it lacks context at the clip start), and this is where the swipe decision happens."""
    t, mo = vs["t"], vs["motion"]
    o = {}
    first = mo[1:fps]
    o["motion_1s"] = float(np.nanmean(first)) if np.isfinite(first).any() else 0.0
    med = float(np.nanmedian(mo)) if np.isfinite(mo).any() else 0.0
    burst = np.flatnonzero(np.nan_to_num(mo, nan=0) > max(2 * med, 0.03))
    changes = ([float(cuts[0])] if len(cuts) else []) + ([float(t[burst[0]])] if len(burst) else [])
    o["first_change_s"] = min(changes) if changes else None
    o["first_cut_s"] = float(cuts[0]) if len(cuts) else None
    k = slice(0, min(len(t), fps // 2))
    o["brightness_0"] = float(vs["brightness"][k].mean()) if len(t) else 0.0
    o["contrast_0"] = float(vs["contrast"][k].mean()) if len(t) else 0.0
    o["colour_0"] = float(vs["colourfulness"][k].mean()) if len(t) else 0.0
    if a is None:
        o.update(sound_start_s=None, loud_0=None, first_hit_s=None)
    else:
        loud = np.flatnonzero(a["db"] > -35)
        o["sound_start_s"] = float(a["t"][loud[0]]) if len(loud) else None
        w = a["t"] < 0.5
        o["loud_0"] = float(10 * np.log10(np.mean(10 ** (a["db"][w] / 10)) + 1e-12)) if w.any() else None
        o["first_hit_s"] = float(a["onsets"][0]) if len(a["onsets"]) else None
    return o


def load_analysis(d):
    d = Path(d)
    preds = np.load(d / "preds.npy")
    atlas = np.load(d / "atlas.npz")
    info = json.loads((d / "times.json").read_text())
    return preds, atlas, info
