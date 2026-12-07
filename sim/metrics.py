"""Turns the signals of one analysed video into a report: scores, a simulated audience, and a list of
what works and what goes wrong, with timestamps.

Usage: python metrics.py [analysis folder ...]      (no argument: every folder in out/)
Writes report.json and brain.bin into each analysis folder.

What is measured and what is guessed:
- Brain signals are TRIBE v2 predictions for an average viewer (not a scan of real people).
- Media signals (cuts, motion, loudness, beats...) are measured from the file.
- The engagement index, the simulated audience and the scores are rules written on top of those.
  They are NOT trained on real view counts yet; calibrate.py fits them to your own reels' stats.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signals as S  # noqa: E402

SIM = Path(__file__).resolve().parent
RUN = SIM.parent
OUT = RUN / "out"
REFERENCE = SIM / "reference.json"
CALIBRATION = SIM / "calibration_model.json"
EDGE_START, EDGE_END, WINDOW = 4, 3, 100  # seconds; TRIBE's input windows are 100 s long

# The engagement index: networks that rise when a viewer is locked onto the screen and the sound,
# minus the network that rises when the mind drifts away from what is in front of it.
ENGAGE = {"visual": 1.0, "dorsal_attention": 1.0, "salience": 0.75, "somatomotor": 0.5, "default": -0.75}
KEYS = ["visual", "somatomotor", "dorsal_attention", "salience", "limbic", "control", "default",
        "faces", "motion", "language", "hearing", "strength", "change"]
LABEL = {**{k: v for k, v in S.NETWORKS.values()}, **{k: v[0] for k, v in S.AREAS.items()},
         "strength": "Overall brain drive", "change": "Brain pattern change"}
MEANING = {
    "visual": "how hard the visual system works on the frames",
    "somatomotor": "body and sound areas: rhythm, movement, felt sound",
    "dorsal_attention": "deliberate attention locked onto the screen",
    "salience": "'this matters, look now' alarm",
    "limbic": "emotional and value areas the model can see (cortex only)",
    "control": "working through something: reading, following a story, problem solving",
    "default": "attention turning inward, daydreaming; also storytelling and social thinking",
    "faces": "faces, bodies and people",
    "motion": "movement on screen",
    "language": "speech and words",
    "hearing": "hearing the sound itself",
    "strength": "how strongly the whole cortex responds",
    "change": "how much the brain's state changes second to second (novelty)",
}


# ---------------------------------------------------------------- helpers
def smooth(x, w=3):
    if len(x) < w:
        return x.copy()
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w // 2, w // 2), mode="edge"), k, mode="valid")


def runs(mask, min_len=1, merge_gap=0):
    """[(start, end_exclusive)] of True runs, merging gaps of <= merge_gap."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for r in out:
        if merged and r[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [tuple(r) for r in merged if r[1] - r[0] >= min_len]


def clock(s):
    s = max(0, int(round(s)))
    return f"{s // 60}:{s % 60:02d}"


def pct_rank(value, values):
    v = [x for x in values if x is not None and np.isfinite(x)]
    if not v:
        return None
    return float(100 * (np.sum(np.array(v) < value) + 0.5 * np.sum(np.array(v) == value)) / len(v))


def clip01(x):
    return float(min(1.0, max(0.0, x)))


def reliable_mask(n):
    m = np.ones(n, bool)
    m[:EDGE_START] = False
    m[max(0, n - EDGE_END):] = False
    for b in range(WINDOW, n, WINDOW):  # jumps at TRIBE window starts are not about the video
        m[max(0, b - 2):b + 2] = False
    return m


# ---------------------------------------------------------------- reference
def build_reference(folders):
    """Fixed yardstick: each video counts once, however long it is."""
    per = {k: [] for k in KEYS}
    for d in folders:
        preds, atlas, _ = S.load_analysis(d)
        b = S.brain_signals(preds, atlas)
        ok = reliable_mask(len(preds))
        for k in KEYS:
            per[k].append(b[k][ok] if ok.any() else b[k])
    ref = {}
    for k in KEYS:
        means = np.array([x.mean() for x in per[k]])
        within = np.mean([x.var() for x in per[k]])
        ref[k] = {"mean": float(means.mean()), "sd": float(math.sqrt(within + means.var()) + 1e-6)}
    ref["_videos"] = [Path(d).name for d in folders]
    REFERENCE.write_text(json.dumps(ref, indent=1))
    return ref


def load_reference():
    """Your own reference (built with --build-reference) if there is one, else the shipped default
    (statistics from 4 short reels; their videos are not part of the repo)."""
    path = REFERENCE if REFERENCE.exists() else SIM / "reference.default.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


# ---------------------------------------------------------------- audience simulation
AUDIENCE_DEFAULT = {"early": 0.2, "k_hook": 1.2, "late": 0.06, "k_engage": 0.45, "k_stale": 0.08}


def audience_params():
    cal = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
    return {**AUDIENCE_DEFAULT, **cal.get("audience", {})}


def simulate_audience(E, stale, n, hook01=0.5, p=None):
    """Share of viewers still watching at the end of each second.

    A swipe-away rate per second. First 3 s: set by the measured opening (hook01, 0-1), because the
    brain model is unreliable at the clip start and that is where the scroll decision happens.
    After that it eases off the way real retention curves flatten, pushed up when the engagement
    index is low or nothing new has happened for a while.
    Defaults are deliberately not generous (about half the viewers gone by 3 s for an average
    opening, as on a typical short-form feed). They are guesses until calibrate.py fits them to
    your real watch times, skip rates and retention graphs.
    """
    p = p or audience_params()
    early = p["early"] * math.exp(-p["k_hook"] * (hook01 - 0.5))
    alive, curve, hz = 1.0, [], []
    for t in range(n):
        if t < 3:
            h = early
        else:
            e = min(2.0, max(-2.0, float(E[t])))
            h = p["late"] * ((t + 1) / 4) ** -0.5 * math.exp(-p["k_engage"] * e + p["k_stale"] * min(8.0, max(0.0, stale[t] - 2)))
        h = min(h, 0.6)
        alive *= 1 - h
        curve.append(alive)
        hz.append(h)
    return np.array(curve), np.array(hz)


# ---------------------------------------------------------------- the report
def analyse(d, ref=None, library=None):
    d = Path(d)
    ref = ref or load_reference()
    preds, atlas, info = S.load_analysis(d)
    n = len(preds)
    video = RUN / "videos" / info["video"]
    if not video.exists():
        video = Path(info.get("model_input", ""))
    b = S.brain_signals(preds, atlas)
    z = {k: (b[k] - ref[k]["mean"]) / ref[k]["sd"] for k in KEYS}
    m, facts = S.media_signals(video, n)
    vinfo = facts["info"]
    duration = vinfo["duration"] or float(n)
    ok = reliable_mask(n)
    core = ok if ok.sum() >= 3 else np.ones(n, bool)

    E = sum(w * z[k] for k, w in ENGAGE.items()) / sum(abs(w) for w in ENGAGE.values())
    Es = smooth(E, 3)
    # "staleness": seconds since anything new happened (a cut, a motion burst, a brain-state jump)
    motion = np.nan_to_num(m["motion"], nan=np.nanmedian(m["motion"]) if np.isfinite(m["motion"]).any() else 0)
    med_motion = float(np.median(motion)) if n else 0
    new = (m["cuts"] > 0) | (motion > max(med_motion * 1.8, 0.02)) | (z["change"] > 0.5)
    stale = np.zeros(n)
    for t in range(n):
        stale[t] = 0 if new[t] else (stale[t - 1] + 1 if t else 1)
    # ---------- the opening (measured from the file: the brain model is unreliable in the first 4 s)
    op = facts.get("open", {})
    fc = op.get("first_change_s")
    after = E[EDGE_START:EDGE_START + 3] if n > EDGE_START + 1 else E
    hook_brain = float(after.mean())  # the first reliable seconds: does the brain stay with it?
    loud0, sound0 = op.get("loud_0"), op.get("sound_start_s")
    hook_parts = {
        # bars set from the spread of real reels: pixel change 0.01-0.36 in the first second,
        # first-half-second loudness -23 to -11 dB, first-frame contrast 0.06-0.39
        "movement in the first second": clip01(op.get("motion_1s", 0) / 0.25),
        "something changes within 1 s": 1.0 if (fc is not None and fc <= 1) or op.get("motion_1s", 0) >= 0.15 else 0.4 if fc is not None and fc <= 2.5 else 0.0,
        "sound from frame one": 0.0 if loud0 is None else clip01((loud0 + 30) / 16) * (1.0 if sound0 is not None and sound0 <= 0.3 else 0.5),
        "first frame reads (light, contrast)": 0.5 * clip01((op.get("brightness_0", 0) - 0.1) / 0.35) + 0.5 * clip01((op.get("contrast_0", 0) - 0.05) / 0.25),
        "brain stays with it after (4-7 s)": clip01(0.5 + hook_brain / 2.0),
    }
    hook_w = {"movement in the first second": 0.25, "something changes within 1 s": 0.2, "sound from frame one": 0.2,
              "first frame reads (light, contrast)": 0.15, "brain stays with it after (4-7 s)": 0.2}
    hook01 = sum(hook_w[k] * v for k, v in hook_parts.items())
    alive, hazard = simulate_audience(E, stale, n, hook01)

    # ---------- headline numbers
    avg_watch = float(np.mean(np.r_[1.0, alive][:-1] + alive) / 2) if n else 0  # mean share watching
    completion = float(alive[-1]) if n else 0
    hold3 = float(alive[min(2, n - 1)]) if n else 0
    mean_E = float(E[core].mean())
    loud = m.get("loudness")
    first_change = next((t for t in range(n) if new[t]), None)
    first_cut = facts["cut_times"][0] if facts["cut_times"] else None

    # ---------- events
    lib_E = (library or {}).get("E_pool")
    flat_level = float(np.percentile(lib_E, 30)) if lib_E is not None and len(lib_E) > 20 else -0.5
    own_low = float(np.percentile(Es[core], 25)) if core.any() else 0
    flat = ((Es < flat_level) | ((Es < own_low) & (stale >= 3))) & ok
    boring = []
    for s, e in runs(flat, min_len=3, merge_gap=1):
        seg = slice(s, e)
        why = []
        if m["cuts"][seg].sum() == 0:
            why.append(f"no cut for {e - s} s")
        if np.nanmean(m["motion"][seg]) < med_motion * 0.7:
            why.append("less movement than the rest of the video")
        if z["visual"][seg].mean() < z["visual"][core].mean() - 0.3:
            why.append("predicted visual response falls")
        if z["dorsal_attention"][seg].mean() < z["dorsal_attention"][core].mean() - 0.3:
            why.append("predicted attention falls")
        if z["default"][seg].mean() > z["default"][core].mean() + 0.3:
            why.append("mind-wandering network rises")
        if loud is not None and np.nanstd(loud[seg]) < 1.0 and np.nanmean(m.get("onsets", np.zeros(n))[seg]) < 1:
            why.append("sound stays flat, few musical hits")
        lost = float(alive[s - 1] - alive[e - 1]) if s else float(1 - alive[e - 1])
        boring.append({"start": s, "end": e, "why": why or ["predicted engagement is low here"],
                       "depth": float(Es[seg].mean()), "viewers_lost": lost})
    drops = []
    d2 = np.r_[Es[2:] - Es[:-2], [0, 0]]
    for t in np.argsort(d2)[:12]:
        if d2[t] > -0.45 or not ok[t] or not ok[min(n - 1, t + 2)]:
            continue
        if any(abs(t - x["at"]) < 4 for x in drops):
            continue
        drops.append({"at": int(t), "size": float(d2[t])})
    drops = sorted(drops[:4], key=lambda x: x["at"])
    peaks = []
    hi = np.percentile(Es[core], 85) if core.any() else 0
    for t in np.argsort(Es)[::-1]:
        if not ok[t] or Es[t] < hi or any(abs(t - p["at"]) < 5 for p in peaks):
            continue
        peaks.append({"at": int(t), "level": float(Es[t])})
        if len(peaks) == 3:
            break
    peaks.sort(key=lambda p: p["at"])

    # ---------- craft facts
    cuts = np.array(facts["cut_times"])
    shots = np.diff(np.r_[0, cuts, duration]) if duration else np.array([duration])
    avg_shot = float(np.mean(shots))
    longest = float(shots.max()) if len(shots) else duration
    longest_at = float(np.r_[0, cuts][int(np.argmax(shots))]) if len(shots) else 0
    vertical = vinfo["height"] > vinfo["width"] * 1.2
    square = abs(vinfo["height"] - vinfo["width"]) <= 0.2 * max(vinfo["width"], 1)
    bright = float(np.nanmean(m["brightness"]))
    dark_share = float(np.nanmean(m["brightness"] < 0.12))
    colour = float(np.nanmean(m["colourfulness"]))
    silence = float(np.nanmean(m["silence"])) if "silence" in m else 1.0
    loud_mean = float(np.nanmean(loud)) if loud is not None else None
    loud_range = float(np.nanpercentile(loud, 95) - np.nanpercentile(loud, 10)) if loud is not None else None
    first_sec_loud = float(loud[0]) if loud is not None and n else None
    end_E = float(E[max(0, n - 5):].mean())

    # ---------- scores (0-100). Strict on purpose: the weakest stretch counts, not only the average.
    win5 = [float(Es[s:s + 5].mean()) for s in range(0, max(1, n - 4)) if ok[s:s + 5].all()]
    worst_E = min(win5) if win5 else mean_E
    worst_at = int(np.argmin([Es[s:s + 5].mean() if ok[s:s + 5].all() else 9 for s in range(0, max(1, n - 4))])) if win5 else 0
    s_brain = 100 * (0.6 * clip01(0.5 + mean_E / 2.0) + 0.4 * clip01(0.5 + worst_E / 2.0))
    s_hook = 100 * hook01
    s_ret = 100 * clip01((avg_watch - 0.15) / 0.55)
    tail_from = int(n * 2 / 3)
    tail = Es[tail_from:max(tail_from + 1, n - EDGE_END)]
    tail_E = float(tail.mean()) if len(tail) else mean_E

    issues, wins = [], []

    def issue(sev, title, detail, fix, times=None, weight=0):
        issues.append({"severity": sev, "title": title, "detail": detail, "fix": fix,
                       "times": times or [], "weight": weight})

    def win(title, detail, times=None):
        wins.append({"title": title, "detail": detail, "times": times or []})

    # hook: judged on what is measured in the first second, plus the first reliable brain seconds
    weak_parts = [k for k, v in hook_parts.items() if v < 0.4]
    peak_hint = f" (your peak at {clock(peaks[0]['at'])})" if peaks else ""
    if hook01 < 0.45:
        issue("critical", "Weak opening", f"Opening score {hook01 * 100:.0f}/100. Weak: {', '.join(weak_parts) or 'everything is middling'}. "
              f"Most viewers decide in the first 1-2 s; the simulation loses {(1 - alive[min(2, n - 1)]) * 100:.0f}% by 3 s.",
              f"Open on your strongest moment{peak_hint}: movement or a face on frame one, sound on frame one, a cut inside the first second.",
              [[0, 3]], 18)
    elif hook01 < 0.6:
        issue("serious", "Opening is only average", f"Opening score {hook01 * 100:.0f}/100. Weak: {', '.join(weak_parts) or 'nothing stands out'}. "
              "Average openings get swiped; this is where most of the views are lost.",
              f"Start on the most striking frame{peak_hint} and make the first second move and sound.", [[0, 3]], 10)
    elif hook01 >= 0.75:
        win("Strong opening", f"Opening score {hook01 * 100:.0f}/100: movement, change and sound arrive in the first second.", [[0, 3]])
    if (fc is None or fc > 2.5) and op.get("motion_1s", 0) < 0.15:
        issue("serious", "Nothing changes at the start",
              "No cut or burst of movement in the first 2.5 s." if fc is None else f"The first cut or burst of movement comes at {fc:.1f} s.",
              "Cut or move within the first second; a still opening reads as a still image in the feed.", [[0, 3]], 10)
    if loud0 is not None and (loud0 < -35 or (sound0 is not None and sound0 > 0.5)):
        issue("serious", "Quiet or late sound at the start",
              f"First half-second averages {loud0:.0f} dB" + (f"; sound starts at {sound0:.1f} s." if sound0 is not None else "; no clear sound yet."),
              "Start the audio on frame one; quiet intros lose people with sound on.", [[0, 1]], 8)
    if op.get("brightness_0", 1) < 0.12:
        issue("warning", "Dark first frame", f"The first frame's brightness is {op['brightness_0'] * 100:.0f}/100; "
              "dark frames read as nothing in a bright feed and make a weak cover.",
              "Open on a brighter shot or lift exposure.", [[0, 1]], 5)
    # the weakest stretch and the ending: an average can hide them, so they are judged on their own
    ending_from = None
    if win5 and worst_E < -0.75 and not any(b["start"] < worst_at + 5 and b["end"] > worst_at for b in boring):
        issue("serious", f"Weakest 5 s: {clock(worst_at)}-{clock(worst_at + 5)}",
              f"Predicted engagement averages {worst_E:+.2f} here, well below the reference. Viewers who reach this point are likely to leave here.",
              "Cut it, shorten it, or replace it with a stronger shot.", [[worst_at, worst_at + 5]], 8)
    if duration >= 15 and len(tail) >= 3 and tail_E < min(0.0, mean_E - 0.5):
        good = [t for t in range(EDGE_START, tail_from + len(tail)) if ok[t] and Es[t] >= max(0.0, mean_E - 0.25)]
        cut_at = (good[-1] + 1) if good else tail_from
        ending_from = cut_at
        dead = n - cut_at
        issue("serious", "The ending loses them",
              f"The last third averages {tail_E:+.2f} against {mean_E:+.2f} for the video as a whole: "
              f"about the last {dead} s add little. A weak ending also kills rewatches, which feed the algorithm.",
              f"End it around {clock(cut_at)}, or move a strong moment to the end so it loops.", [[cut_at, n]], 10)
    # boredom and drops
    for bz in sorted(boring, key=lambda x: -x["viewers_lost"])[:4]:
        if ending_from is not None and bz["start"] >= ending_from - 2:
            continue  # already covered by "The ending loses them"
        sev = "serious" if bz["viewers_lost"] > 0.05 else "warning"
        issue(sev, f"Flat stretch {clock(bz['start'])}-{clock(bz['end'])}",
              "Predicted engagement sags here: " + "; ".join(bz["why"]) +
              f". About {bz['viewers_lost'] * 100:.0f}% of the simulated viewers leave in this stretch.",
              "Trim it, cut to a new angle, add a text beat or a sound hit, or move a stronger moment here.",
              [[bz["start"], bz["end"]]], 9 if sev == "serious" else 5)
    for dr in drops:
        if ending_from is not None and dr["at"] >= ending_from - 3:
            continue
        issue("warning", f"Sudden drop at {clock(dr['at'])}",
              f"Predicted engagement falls by {-dr['size']:.2f} within 2 s.",
              "Check what changes at this moment (a weaker shot, a lull in the music, a slow transition).",
              [[dr["at"], dr["at"] + 2]], 4)
    if peaks:
        win("Best moments", ", ".join(clock(p["at"]) for p in peaks) +
            " are where predicted engagement peaks. Good candidates for the cover frame or the opening.",
            [[p["at"], p["at"] + 2] for p in peaks])
    # length and pacing
    if duration > 90:
        issue("serious", "Long for a reel", f"{clock(duration)} long. The simulated audience keeps "
              f"{completion * 100:.0f}% to the end.", "Cut a shorter version; most short-form viewers decide in seconds.",
              weight=8)
    elif duration > 45 and completion < 0.2:
        issue("warning", "Few reach the end", f"Only {completion * 100:.0f}% of the simulated audience reaches the end.",
              "Tighten the middle or end sooner.", weight=5)
    if longest > 6 and len(cuts) > 0:
        issue("warning", f"Long shot at {clock(longest_at)}", f"One shot runs {longest:.1f} s without a cut.",
              "Unless it is the best shot, split it or speed it up.", [[longest_at, longest_at + longest]], 4)
    if len(cuts) == 0 and duration > 8:
        issue("info", "One continuous shot", "No hard cuts found. Fine for a one-take or glitch piece, "
              "but every second has to earn its place on motion and sound alone.", "", weight=0)
    if "beat_lock" in facts:
        if facts["beat_lock"] > 0.7:
            win("Cut to the beat", f"Cuts land at the same point of the beat each time (lock {facts['beat_lock']:.2f}, "
                f"random would be about {facts['beat_lock_chance']:.2f}).")
        elif facts["beat_lock"] < max(0.35, facts["beat_lock_chance"] * 1.3) and facts.get("beat_strength", 0) > 0.3:
            issue("warning", "Cuts ignore the music", f"The music has a clear beat ({facts['bpm']:.0f} BPM) but the cuts "
                  f"do not follow it (lock {facts['beat_lock']:.2f}).", "Snap cuts to beats or bar starts.", weight=4)
    # sound
    if not vinfo["has_audio"]:
        issue("serious", "No sound", "The video has no audio track. Sound-on viewers get nothing to latch onto.",
              "Add music or sound design.", weight=10)
    elif silence > 0.2:
        issue("warning", "Lots of silence", f"{silence * 100:.0f}% of the video is near-silent.",
              "Fill gaps with room tone, music or sound effects.", weight=4)
    if loud_mean is not None and loud_mean < -28:
        issue("warning", "Quiet mix", f"Average loudness {loud_mean:.0f} dB; it will play quieter than the videos around it.",
              "Master to about -14 LUFS.", weight=3)
    # picture
    if not vertical and not square:
        issue("serious", "Landscape video", f"{vinfo['width']}x{vinfo['height']}: in a vertical feed it fills about a "
              "third of the screen.", "Export a 9:16 version (reframe or crop).", weight=8)
    if dark_share > 0.3:
        issue("warning", "Many dark frames", f"{dark_share * 100:.0f}% of the frames are very dark.",
              "Lift shadows or swap the darkest shots.", weight=3)
    # brain profile
    if z["default"][core].mean() > 0.5:
        issue("warning", "Mind-wandering stays high", "The default-mode network sits above average for most of the "
              "video: the model expects attention to drift inward.",
              "More change on screen, faces, text beats or a clearer story.", weight=5)
    if z["faces"][core].mean() > 0.5:
        win("People land", "Face and body areas respond above average.")
    if mean_E > 0.4:
        win("Holds attention overall", f"Average predicted engagement is {mean_E:+.2f}, above the reference set.")
    if duration >= 15 and tail_E > mean_E + 0.3:
        win("Strong ending", "Engagement rises through the last third, good for rewatches.")
    if facts.get("loop_similarity", 0) > 0.75:
        win("Loops cleanly", "The last frame looks like the first, so an auto-replay feels seamless.")

    # craft: penalties from the issues. Flat stretches and drops are capped, and opening problems are
    # left out, because the audience and hook scores already pay for them.
    OPENING = ("Weak opening", "Opening is only average", "Nothing changes at the start", "Quiet or late sound", "Dark first frame")

    def cost(i):
        return i["weight"] * (1.4 if i["severity"] in ("serious", "critical") else 1.0)
    flat_cost = min(20.0, sum(cost(i) for i in issues if i["title"].startswith(("Flat stretch", "Sudden drop"))))
    other = sum(cost(i) for i in issues if not i["title"].startswith(("Flat stretch", "Sudden drop") + OPENING))
    s_craft = max(0.0, 100 - flat_cost - other * 1.2)
    total = 0.3 * s_brain + 0.3 * s_hook + 0.25 * s_ret + 0.15 * s_craft
    features = {"brain": s_brain, "hook": s_hook, "retention": s_ret, "craft": s_craft, "total": total,
                "mean_E": mean_E, "hook_E": hook_brain, "worst_E": worst_E, "tail_E": tail_E, "hook01": hook01,
                "avg_watch": avg_watch, "completion": completion, "hold3": hold3,
                "duration": duration, "log_duration": math.log(max(duration, 1.0)), "avg_shot": avg_shot,
                "default_z": float(z["default"][core].mean()), **{"open_" + k: v for k, v in op.items() if v is not None}}
    chance, calibrated, cal_info = hit_chance(features)
    # Verdict: strict bands, and a real problem caps it however good the average looks.
    bands = [(80, "Strong"), (65, "Promising"), (50, "Mixed"), (35, "Weak"), (-1, "Likely to flop")]
    level = next(i for i, (lo, _) in enumerate(bands) if total >= lo)
    caps = []
    n_serious = sum(i["severity"] == "serious" for i in issues)
    if any(i["severity"] == "critical" for i in issues):
        caps.append((3, "a critical problem"))
    if n_serious >= 2:
        caps.append((2, f"{n_serious} serious problems"))
    elif n_serious == 1:
        caps.append((1, "a serious problem"))
    capped_by = None
    for cap, why in caps:
        if level < cap:
            level, capped_by = cap, why
    verdict = bands[level][1]
    if capped_by:
        verdict += f" (held back by {capped_by})"
    proven = bool(cal_info.get("trusted"))

    # ---------- detailed metric table. Every metric is scored on its own against a fixed target
    # (0-100, Good 75+, OK 50+, Weak 25+, Bad below), never against the other videos in the library.
    # Descriptive facts (tempo, number of cuts...) have no score: there is no right value.
    rows = []

    def lin(x, zero, full):
        """0 at `zero`, 100 at `full` (either direction), clipped."""
        return None if x is None else 100 * clip01((x - zero) / (full - zero))

    def window(x, ok_lo, ok_hi, zero_lo, zero_hi):
        """100 inside [ok_lo, ok_hi], falling to 0 at zero_lo / zero_hi."""
        if x is None:
            return None
        if x < ok_lo:
            return lin(x, zero_lo, ok_lo)
        if x > ok_hi:
            return lin(x, zero_hi, ok_hi)
        return 100.0

    def brainz(v):
        return lin(v, -1.0, 1.0)  # reference average (0) = 50, one SD above = 100

    def row(group, name, value, unit="", fmt="{:.2f}", note="", key=None, score=None, target=""):
        import re
        dec = re.search(r"\.(\d)f", fmt)
        rows.append({"group": group, "name": name, "value": None if value is None else float(value),
                     "text": "n/a" if value is None else fmt.format(value) + (f" {unit}" if unit else ""),
                     "note": note, "key": key or name, "decimals": int(dec.group(1)) if dec else 2,
                     "signed": "+" in fmt, "unit": unit,
                     "score": None if score is None or not np.isfinite(score) else float(score), "target": target})

    A, O, B, BA, P, SO, PI = ("Audience (simulated)", "Opening (measured)", "Brain (predicted)", "Brain areas (predicted)",
                              "Pacing", "Sound", "Picture")
    row(A, "Still watching after 3 s", hold3 * 100, "%", "{:.0f}", "the scroll decision", "hold3", lin(hold3 * 100, 30, 75), "70%+ strong, under 40% weak")
    row(A, "Average watch", avg_watch * 100, "% of the video", "{:.0f}", "", "avg_watch", lin(avg_watch * 100, 15, 60), "50%+ of the video")
    row(A, "Average watch time", avg_watch * duration, "s", "{:.1f}", "", "watch_time")
    row(A, "Reach the end", completion * 100, "%", "{:.0f}", "", "completion", lin(completion * 100, 5, 40), "30%+ reach the end")
    fc_score = 100.0 if op.get("motion_1s", 0) >= 0.15 else (0.0 if fc is None else lin(fc, 3.0, 1.0))
    row(O, "Opening score", hook01 * 100, "/100", "{:.0f}", "first second, measured from the file", "hook01", hook01 * 100, "75+")
    row(O, "Movement in the first second", op.get("motion_1s", 0) * 100, "", "{:.1f}", "pixel change per frame, 0-100", "open_motion",
        lin(op.get("motion_1s", 0) * 100, 0, 25), "15+")
    row(O, "First cut or burst of movement", fc, "s", "{:.1f}", "constant movement counts" if op.get("motion_1s", 0) >= 0.15 else "", "open_change",
        fc_score, "within 1 s")
    row(O, "Sound starts", sound0, "s", "{:.2f}", "first moment above -35 dB", "open_sound",
        0.0 if sound0 is None else lin(sound0, 1.5, 0.3), "by 0.3 s")
    row(O, "Loudness, first half-second", loud0, "dB", "{:.0f}", "", "open_loud", None if loud0 is None else lin(loud0, -30, -14), "-14 dB or louder")
    row(O, "First frame brightness", op.get("brightness_0", 0) * 100, "", "{:.0f}", "0-100", "open_bright",
        window(op.get("brightness_0", 0) * 100, 30, 75, 8, 97), "30-75")
    row(O, "First frame contrast", op.get("contrast_0", 0) * 100, "", "{:.0f}", "0-100", "open_contrast", lin(op.get("contrast_0", 0) * 100, 5, 30), "25+")
    row(B, "Engagement index, average", mean_E, "", "{:+.2f}", "0 = reference average", "mean_E", brainz(mean_E), "+0.5 or higher")
    row(B, "Engagement index, 4-7 s", hook_brain, "", "{:+.2f}", "first reliable seconds after the opening", "hook_E", brainz(hook_brain), "+0.5 or higher")
    row(B, "Weakest 5 s", worst_E, "", "{:+.2f}", f"at {clock(worst_at)}", "worst_E", brainz(worst_E), "above 0")
    row(B, "Last third", tail_E, "", "{:+.2f}", "the ending", "tail_E", brainz(tail_E), "+0.5 or higher")
    row(B, "Engagement index, last 5 s", end_E, "", "{:+.2f}", "edge of clip: less reliable", "end_E", brainz(end_E), "+0.5 or higher")
    row(B, "Engagement swing", float(np.std(E[core])), "", "{:.2f}", "how much it rises and falls", "swing_E")
    flat_s = sum(x["end"] - x["start"] for x in boring)
    row(B, "Time in flat stretches", flat_s, "s", "{:.0f}", f"{100 * flat_s / max(duration, 1):.0f}% of the video", "flat_s",
        lin(100 * flat_s / max(duration, 1), 40, 0), "none")
    UP = {"visual", "dorsal_attention", "salience", "somatomotor", "faces", "motion", "hearing", "strength"}
    for k in KEYS:
        if k == "change":
            continue
        v = float(z[k][core].mean())
        sc = brainz(v) if k in UP else brainz(-v) if k == "default" else None
        tg = "above 0 (higher = more)" if k in UP else "below 0 (lower = less drifting)" if k == "default" else ""
        row(BA, LABEL[k], v, "", "{:+.2f}", MEANING[k], "z_" + k, sc, tg)
    row(P, "Length", duration, "s", "{:.1f}", "", "duration", window(duration, 7, 25, 2, 70), "7-25 s")
    row(P, "Cuts", len(cuts), "", "{:.0f}", "", "cuts")
    row(P, "Average shot", avg_shot, "s", "{:.1f}", "", "avg_shot", window(avg_shot, 0.7, 3.0, 0.2, 8.0) if len(cuts) else None,
        "0.7-3 s" if len(cuts) else "one continuous shot")
    row(P, "Longest shot", longest, "s", "{:.1f}", f"starts {clock(longest_at)}", "longest_shot", lin(longest, 12, 4) if len(cuts) else None,
        "4 s or less" if len(cuts) else "")
    row(P, "Movement", med_motion * 100, "", "{:.1f}", "average pixel change per frame, 0-100", "motion", lin(med_motion * 100, 1, 8), "8+")
    row(P, "Loops back to start", facts.get("loop_similarity"), "", "{:.2f}", "1 = last frame matches first", "loop",
        lin(facts.get("loop_similarity"), 0.4, 0.9), "0.9+")
    row(SO, "Tempo", facts.get("bpm"), "BPM", "{:.0f}", "", "bpm")
    row(SO, "Beat strength", facts.get("beat_strength"), "", "{:.2f}", "0 = no steady beat, 1 = metronome", "beat",
        lin(facts.get("beat_strength"), 0.0, 0.6), "0.6+")
    bl, blc = facts.get("beat_lock"), facts.get("beat_lock_chance")
    row(SO, "Cuts locked to the beat", bl, "", "{:.2f}", f"random cuts would give about {blc:.2f}" if blc else "", "beat_lock",
        None if bl is None else lin(bl, blc, 0.8), "0.8+")
    row(SO, "Average loudness", loud_mean, "dB", "{:.1f}", "", "loudness", window(loud_mean, -18, -8, -32, 0), "-18 to -8 dB")
    row(SO, "Loudness range", loud_range, "dB", "{:.1f}", "dynamics", "loud_range")
    row(SO, "Near-silent", silence * 100, "%", "{:.0f}", "", "silence", lin(silence * 100, 25, 0), "under 5%")
    row(PI, "Frame", None, note="vertical" if vertical else "square" if square else "landscape", key="frame",
        score=100.0 if vertical else 60.0 if square else 15.0, target="9:16 vertical")
    rows[-1]["text"] = f"{vinfo['width']}x{vinfo['height']}"
    row(PI, "Brightness", bright * 100, "", "{:.0f}", "0-100", "brightness", window(bright * 100, 30, 70, 8, 95), "30-70")
    row(PI, "Dark frames", dark_share * 100, "%", "{:.0f}", "", "dark", lin(dark_share * 100, 40, 0), "under 10%")
    row(PI, "Colourfulness", colour * 100, "", "{:.0f}", "0-100", "colour", lin(colour * 100, 5, 35), "35+")

    # ---------- segments: the video in chunks, each rated, with a frame
    seg_len = 3 if n <= 30 else 5 if n <= 90 else 10 if n <= 240 else 20
    lo_E = float(np.percentile(Es[core], 33)) if core.any() else 0
    hi_E = float(np.percentile(Es[core], 67)) if core.any() else 0
    AREA_KEYS = ["visual", "dorsal_attention", "salience", "somatomotor", "faces", "language", "default"]
    segments = []
    from PIL import Image
    for i, s in enumerate(range(0, n, seg_len)):
        e = min(n, s + seg_len)
        sl = slice(s, e)
        e_mean = float(Es[sl].mean())
        rel = bool(ok[sl].mean() >= 0.5)
        rating = "strong" if e_mean >= max(hi_E, 0) else "weak" if (e_mean <= lo_E or e_mean < flat_level) else "ok"
        zs = {k: float(z[k][sl].mean()) for k in AREA_KEYS if k != "default"}
        top = max(zs, key=zs.get)
        low = min(zs, key=zs.get)
        tags = [x for x, hit in (("flat", any(b["start"] < e and b["end"] > s for b in boring)),
                                 ("best moment", any(s <= p["at"] < e for p in peaks)),
                                 ("drop", any(s <= dd["at"] + 1 < e for dd in drops))) if hit]
        frame_file = None
        fr, ft = facts.get("frames"), facts.get("frame_t")
        if fr is not None and len(fr):
            j = int(np.argmin(np.abs(ft - (s + e) / 2)))
            Image.fromarray(fr[j]).save(d / f"seg_{i:02d}.jpg", quality=82)
            frame_file = f"seg_{i:02d}.jpg"
        segments.append({
            "start": s, "end": e, "rating": rating, "reliable": rel, "engagement": e_mean,
            "lost": float((alive[s - 1] if s else 1.0) - alive[e - 1]),
            "cuts": int(m["cuts"][sl].sum()),
            "motion": None if not np.isfinite(np.nanmean(m["motion"][sl])) else float(np.nanmean(m["motion"][sl]) * 100),
            "loudness": None if loud is None or not np.isfinite(np.nanmean(loud[sl])) else float(np.nanmean(loud[sl])),
            "mind_wandering": float(z["default"][sl].mean()),
            "top": LABEL[top], "top_z": zs[top], "low": LABEL[low], "low_z": zs[low], "tags": tags, "frame": frame_file})

    series = {
        "engagement": E, "engagement_smooth": Es, "audience": alive, "swipe_rate": hazard,
        **{"z_" + k: z[k] for k in KEYS},
        "cuts": m["cuts"], "motion": m["motion"], "brightness": m["brightness"],
        "loudness": m.get("loudness", np.full(n, np.nan)), "onsets": m.get("onsets", np.zeros(n)),
        "stale": stale,
    }
    # The learned chance model may use any measured metric, so give it the full table.
    features.update({"m_" + r["key"]: r["value"] for r in rows if r["value"] is not None})
    chance, calibrated, cal_info = hit_chance(features)
    proven = bool(cal_info.get("trusted"))
    report = {
        "name": d.name, "video": info["video"], "video_url": "/videos/" + info["video"], "rows": n,
        "duration": duration, "padded": info.get("padded", False), "frame": vinfo,
        "scores": {"total": total, "brain": s_brain, "hook": s_hook, "retention": s_ret, "craft": s_craft},
        "verdict": verdict, "chance": chance, "calibrated": calibrated, "proven": proven, "calibration": cal_info,
        "hook_parts": [{"name": k, "value": v, "weight": hook_w[k]} for k, v in hook_parts.items()],
        "audience": {"hold3": hold3, "avg_watch": avg_watch, "completion": completion,
                     "watch_time": avg_watch * duration},
        "issues": sorted(issues, key=lambda i: ["critical", "serious", "warning", "info"].index(i["severity"])),
        "wins": wins, "boring": boring, "drops": drops, "peaks": peaks, "segments": segments,
        "cut_times": facts["cut_times"], "metrics": rows, "features": features,
        "series": {k: [None if not np.isfinite(x) else round(float(x), 4) for x in v] for k, v in series.items()},
        "labels": {"z_" + k: LABEL[k] for k in KEYS}, "meanings": {"z_" + k: MEANING[k] for k in KEYS},
        "unreliable": [[0, EDGE_START], [max(0, n - EDGE_END), n]] +
                      [[b - 2, b + 2] for b in range(WINDOW, n, WINDOW)],
        "reference_videos": ref["_videos"],
    }
    (d / "report.json").write_text(json.dumps(report))
    if not (d / "thumb.jpg").exists():
        import subprocess
        subprocess.run([S.FF, "-v", "error", "-y", "-ss", f"{max(0.0, duration / 3):.2f}", "-i", str(video),
                        "-frames:v", "1", "-vf", "scale=240:-2", str(d / "thumb.jpg")], check=False)
    packed = np.clip(np.round((preds + 1) * 127.5), 0, 255).astype(np.uint8)  # -1..1 -> bytes
    (d / "brain.bin").write_bytes(packed.tobytes())
    return report


def hit_chance(f):
    """Chance this reel beats your median reel (more views than half of your reels).

    Calibrated: a model fitted on your past reels' real results, switched on only when it predicted
    reels it had not seen clearly better than a coin flip (calibrate.py). This is the one to trust.
    Rough: until then, an estimate from the score, kept inside 25-75% with a wide range, because no
    rule written without your data has earned the right to say 10% or 90%. If your real results
    show the scores do not predict your views, the rough estimate is pulled further toward 50%."""
    info = {"trusted": False, "n": 0, "kind": "rough"}
    c = {}
    if CALIBRATION.exists():
        c = json.loads(CALIBRATION.read_text(encoding="utf-8-sig"))
        info.update({"trusted": bool(c.get("trusted")), "n": c.get("n", 0), "auc": c.get("loo_auc"),
                     "accuracy": c.get("loo_accuracy"), "watch_error_s": c.get("audience_loo_error_s"),
                     "skip_error": c.get("audience_loo_skip_error"), "audience_n": c.get("audience_n", 0),
                     "median_views": c.get("median")})
        if "weights" in c and c.get("trusted"):
            x = sum(c["weights"][k] * (f.get(k, c["mean"][k]) - c["mean"][k]) / c["scale"][k] for k in c["weights"]) + c["bias"]
            p = 1 / (1 + math.exp(-x))
            spread = 0.1 if c.get("n", 0) >= 20 else 0.15
            info.update(kind="calibrated", low=max(0.02, p - spread), high=min(0.98, p + spread))
            return p, c.get("n", 0), info
    strength = 0.25
    if c.get("loo_auc") is not None and c.get("n", 0) >= 8:
        strength *= max(0.2, min(1.0, (c["loo_auc"] - 0.5) / 0.15))  # your data says the scores predict little
    p = 0.5 + strength * math.tanh((f["total"] - 60) / 15)
    info.update(low=max(0.1, p - 0.17), high=min(0.9, p + 0.17))
    return p, 0, info


def library_pool(folders):
    pool = []
    for d in folders:
        r = Path(d) / "report.json"
        if r.exists():
            rep = json.loads(r.read_text())
            pool.append(rep["features"]["mean_E"])
    # per-second pool of the engagement index from the reference set, for "flat" thresholds
    E_pool = []
    ref = load_reference()
    for name in ref["_videos"]:
        d = OUT / name
        if (d / "preds.npy").exists():
            preds, atlas, _ = S.load_analysis(d)
            b = S.brain_signals(preds, atlas)
            E = sum(w * (b[k] - ref[k]["mean"]) / ref[k]["sd"] for k, w in ENGAGE.items()) / sum(abs(w) for w in ENGAGE.values())
            E_pool.extend(E[reliable_mask(len(E))].tolist())
    return {"E_pool": np.array(E_pool), "video_means": pool}


def all_analyses():
    return [d for d in sorted(OUT.iterdir()) if (d / "preds.npy").exists()]


if __name__ == "__main__":
    if sys.argv[1:2] == ["--build-reference"]:  # metrics.py --build-reference "name" "name" ...
        ref = build_reference([OUT / x for x in sys.argv[2:]])
        for k in KEYS:
            print(f"{k:18s} mean {ref[k]['mean']:+.3f}  sd {ref[k]['sd']:.3f}")
        sys.exit(0)
    folders = [Path(a) for a in sys.argv[1:]] or all_analyses()
    lib = library_pool(all_analyses())
    for d in folders:
        r = analyse(d, library=lib)
        print(f"{r['name']:40s} total {r['scores']['total']:5.1f}  brain {r['scores']['brain']:5.1f}  "
              f"hook {r['scores']['hook']:5.1f}  retention {r['scores']['retention']:5.1f}  craft {r['scores']['craft']:5.1f}"
              f"  watch {r['audience']['avg_watch'] * 100:4.0f}%  end {r['audience']['completion'] * 100:4.0f}%  "
              f"issues {len(r['issues'])}  -> {r['verdict']}")
