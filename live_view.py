"""Builds reel_run/live.html: a rotatable 3D brain playing in sync with each video.

Run after run_reel.py and plot_reel.py. Open live.html in a browser; no server or internet needed.
Writes live.html (from live_template.html) and live_data.js.
"""
import base64
import json
from pathlib import Path
from urllib.parse import quote

import imageio_ffmpeg
import numpy as np
import pandas as pd
from nilearn import datasets, surface

HERE = Path(__file__).resolve().parent
VMAX = 1.0  # activity is stored as one byte per vertex over -VMAX..VMAX; the viewer colours 0..0.5
EDGE_START, EDGE_END = 4.0, 3.0  # seconds at each end of a clip where the prediction is less reliable


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def mesh():
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    out = {}
    for h in ("left", "right"):
        coords, faces = surface.load_surf_mesh(fs[f"pial_{h}"])  # folded (not inflated) surface
        sulc = surface.load_surf_data(fs[f"sulc_{h}"])
        out[h] = {"xyz": b64(np.asarray(coords, "<f4")), "tri": b64(np.asarray(faces, "<u2")),
                  "sulc": b64(np.asarray(sulc, "<f4"))}
    return out


def thumbnail(video, second):
    """A small JPEG of one frame, as a data URI."""
    import io
    from PIL import Image
    gen = imageio_ffmpeg.read_frames(str(video), input_params=["-ss", f"{second:.2f}"],
                                     output_params=["-vf", "scale=-2:120", "-frames:v", "1"])
    size = next(gen)["size"]
    img = Image.frombuffer("RGB", size, next(gen), "raw", "RGB", 0, 1)
    gen.close()
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    videos = []
    for d in sorted((HERE / "out").iterdir(), key=lambda p: p.stat().st_mtime):
        if not (d / "timeline.csv").exists():
            continue
        info = json.loads((d / "times.json").read_text())
        source = HERE / "videos" / info["video"]
        if not source.exists():
            print("skipped, video not in videos folder:", info["video"])
            continue
        preds = np.load(d / "preds.npy")
        table = pd.read_csv(d / "timeline.csv")
        # one byte per vertex per second: -VMAX..VMAX -> 0..255
        packed = np.clip(np.round((preds / VMAX + 1) * 127.5), 0, 255).astype(np.uint8)
        videos.append({
            "name": d.name, "src": "videos/" + quote(info["video"]),
            "thumb": thumbnail(source, len(table) / 3), "rows": len(preds), "act": b64(packed),
            "series": {n: table[n].round(4).tolist() for n in ("Visual", "Auditory", "Frontal")}})
        print("added", d.name)
    data = {"vmax": VMAX, "edge": [EDGE_START, EDGE_END], "mesh": mesh(), "videos": videos}
    (HERE / "live_data.js").write_text("window.TRIBE = " + json.dumps(data).replace("</", "<\\/") + ";", encoding="utf-8")
    (HERE / "live.html").write_text((HERE / "live_template.html").read_text(encoding="utf-8"), encoding="utf-8")
    print("wrote", HERE / "live.html")


if __name__ == "__main__":
    main()
