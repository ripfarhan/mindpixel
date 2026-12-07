"""Brain map and second-by-second graph for the results of run_reel.py.

Usage: python plot_reel.py            (every folder in out/ that has preds.npy)
Writes brain_map.png, timeline.png and timeline.csv next to preds.npy.
"""
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from nilearn import datasets, plotting, surface

HERE = Path(__file__).resolve().parent
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
# The video model looks at 4 s clips ending at each timestep, and the brain model sees the whole
# clip at once with nothing after it, so the first 4 s and the last 3 s are less reliable.
EDGE_START, EDGE_END = 4.0, 3.0
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#104281", "#2a78d6", "#9ec5f4", "#f0efec", "#f2a9a8", "#e34948", "#8f1f1f"])
# group name: (colour, Destrieux regions)
GROUPS = {
    "Visual": ("#2a78d6", [
        "G_cuneus", "G_occipital_middle", "G_occipital_sup", "G_oc-temp_lat-fusifor",
        "G_oc-temp_med-Lingual", "G_and_S_occipital_inf", "Pole_occipital", "S_calcarine",
        "S_oc_middle_and_Lunatus", "S_oc_sup_and_transversal", "S_occipital_ant",
        "S_oc-temp_lat", "S_oc-temp_med_and_Lingual", "S_collat_transv_post"]),
    "Auditory": ("#eb6834", [
        "G_temp_sup-G_T_transv", "S_temporal_transverse", "G_temp_sup-Plan_tempo",
        "G_temp_sup-Lateral"]),
    "Frontal": ("#1baf7a", None),  # every region with "front" in its name
}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def brain_map(d, preds, atlas, title):
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    mean = preds.mean(axis=0)
    vmax = float(np.percentile(np.abs(mean), 99.5))
    n = len(mean) // 2
    fig = plt.figure(figsize=(12, 9))
    views = [("left", "lateral"), ("right", "lateral"), ("left", "medial"), ("right", "medial")]
    for i, (hemi, view) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        plotting.plot_surf_stat_map(
            fs[f"pial_{hemi}"], mean[:n] if hemi == "left" else mean[n:], hemi=hemi, view=view,
            bg_map=surface.load_surf_data(fs[f"sulc_{hemi}"]), cmap=DIVERGING,
            vmin=-vmax, vmax=vmax, colorbar=False, axes=ax)
        ax.set_title(f"{hemi.title()} hemisphere, {'outer' if view == 'lateral' else 'inner'} side",
                     fontsize=11, color=INK2, y=0.94)
    fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0.12, wspace=0, hspace=0)
    cax = fig.add_axes([0.3, 0.075, 0.4, 0.018])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(Normalize(-vmax, vmax), DIVERGING),
                      cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_label("Predicted response in z-score units, averaged over the whole video (blue = lower, red = higher)")
    fig.suptitle(f"{title}: predicted average-brain response (TRIBE v2)", fontsize=15, y=0.97)
    fig.savefig(d / "brain_map.png", dpi=150)
    plt.close(fig)


def thumbnails(video, seconds):
    """One small frame at each requested second."""
    frames = []
    for s in seconds:
        gen = imageio_ffmpeg.read_frames(str(video), input_params=["-ss", f"{s:.2f}"],
                                         output_params=["-vf", "scale=320:180:force_original_aspect_ratio=decrease,"
                                                        "pad=320:180:(ow-iw)/2:(oh-ih)/2:color=0xfcfcfb",
                                                        "-frames:v", "1"])
        meta = next(gen)
        w, h = meta["size"]
        frames.append(np.frombuffer(next(gen), np.uint8).reshape(h, w, 3))
        gen.close()
    return frames


def timeline(d, preds, atlas, info):
    names = [str(x) for x in atlas["names"]]
    t = np.array(info["times"], float)
    table = {"second": t}
    for group, (_, regions) in GROUPS.items():
        if regions is None:
            regions = [x for x in names if "front" in x.lower()]
        missing = set(regions) - set(names)
        if missing:
            raise ValueError(f"{group}: regions not in atlas: {sorted(missing)}")
        mask = np.isin(atlas["labels"], [names.index(x) for x in regions])
        table[group] = preds[:, mask].mean(axis=1)
    table["Whole cortex strength"] = np.abs(preds).mean(axis=1)
    df = pd.DataFrame(table)
    df.to_csv(d / "timeline.csv", index=False, float_format="%.4f")

    end = t[-1] + info["TR"]
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 3.2, 1.7], hspace=0.32,
                          left=0.06, right=0.92, top=0.9, bottom=0.07)
    strip, ax, ax2 = (fig.add_subplot(g) for g in gs)

    video = HERE / "videos" / info["video"]
    strip.set_xlim(0, end)
    strip.set_ylim(0, 1)
    strip.axis("off")
    if video.exists():
        step = max(1, int(np.ceil(end / 12)))
        starts = np.arange(0, end - 1, step)
        for s, img in zip(starts, thumbnails(video, starts + 0.5)):
            width = min(step, end - s)
            strip.imshow(img, extent=(s + 0.08, s + width - 0.08, 0, 1), aspect="auto")
            strip.set_title("Video frames", loc="left", fontsize=11, color=INK2)
        strip.set_xlim(0, end)
        strip.set_ylim(0, 1)

    x = t + info["TR"] / 2
    ends = []
    for group, (color, _) in GROUPS.items():
        ax.plot(x, df[group], color=color, lw=2, label=group)
        ends.append([df[group].iloc[-1], group, color])
    ax.axhline(0, color="#c3c2b7", lw=1)
    lo, hi = ax.get_ylim()
    gap, last = (hi - lo) * 0.07, -np.inf
    for y, group, color in sorted(ends):  # direct labels, nudged apart
        last = max(y, last + gap)
        ax.plot([end + 0.4], [last], "o", ms=7, color=color, clip_on=False)
        ax.text(end + 0.9, last, group, va="center", fontsize=11, color=INK2, clip_on=False)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=11)
    ax.set_title("Predicted response by brain area group", loc="left", fontsize=11, color=INK2)

    ax2.plot(x, df["Whole cortex strength"], color="#2a78d6", lw=2)
    ax2.set_ylim(bottom=0)
    ax2.set_title("Whole cortex strength (average size of the response, ignoring direction)",
                  loc="left", fontsize=11, color=INK2)
    ax2.set_xlabel("Video time (seconds)")
    tick = 5 if end <= 90 else 30 if end <= 600 else 60
    for a in (ax, ax2):
        a.set_xlim(0, end)
        a.set_xticks(np.arange(0, end, tick))
        if tick >= 30:
            a.set_xticklabels([f"{int(s) // 60}:{int(s) % 60:02d}" for s in np.arange(0, end, tick)])
        a.grid(color=GRID, lw=0.8)
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
        a.axvspan(0, EDGE_START, color="#e1e0d9", alpha=0.5, lw=0, zorder=0)
        a.axvspan(end - EDGE_END, end, color="#e1e0d9", alpha=0.5, lw=0, zorder=0)
    ax.text(EDGE_START / 2, ax.get_ylim()[0], "clip edge:\nless reliable", ha="center", va="bottom",
            fontsize=9, color=MUTED)
    ax.text(end - EDGE_END / 2, ax.get_ylim()[0], "clip\nedge", ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.set_ylabel("z-score units")
    fig.suptitle(f"{d.name}: second-by-second predicted brain response (TRIBE v2)",
                 fontsize=15, x=0.06, ha="left", y=0.965)
    fig.savefig(d / "timeline.png", dpi=140)
    plt.close(fig)
    return df


def main():
    for d in sorted((HERE / "out").iterdir()):
        if not (d / "preds.npy").exists():
            continue
        preds = np.load(d / "preds.npy")
        atlas = np.load(d / "atlas.npz")
        info = json.loads((d / "times.json").read_text())
        brain_map(d, preds, atlas, d.name)
        df = timeline(d, preds, atlas, info)
        print(d.name, "done")
        for col in df.columns[1:]:
            top = df.nlargest(5, col)
            print(f"  {col}: highest at", ", ".join(f"{int(s)}s ({v:.3f})" for s, v in zip(top.second, top[col])),
                  f"| lowest at {int(df.second[df[col].idxmin()])}s ({df[col].min():.3f})")


if __name__ == "__main__":
    main()
