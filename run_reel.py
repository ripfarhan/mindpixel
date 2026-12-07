"""Predict average-brain fMRI responses to reels with TRIBE v2 (video + audio only).

The reels have music, not speech, so the text branch is switched off: no LLaMA, no
transcription. The model fills the text input with zeros, which it was trained to handle.

Usage: run_reel.py [--pad] [video ...]
  --pad   letterbox each video to a square (black bars) before running, so the video model
          sees the whole frame instead of its centre crop. Output goes to out/<name> pad/.
Output per video, in out/<video name>/:
  preds.npy      (n_seconds, 20484) predicted activity on the fsaverage5 cortex, left then right
  times.json     start time in seconds of each row
  atlas.npz      Destrieux region label per vertex + inflated mesh coordinates (for plotting)
"""
import json, os, sys, time, traceback
from pathlib import Path

# The video and audio models (about 7 GB) live in D:\tribe_run\hf. Point there whoever launches this
# script, and stay offline so a slow Hugging Face check can never stall a run.
os.environ.setdefault("HF_HOME", r"D:\tribe_run\hf")
if (Path(os.environ["HF_HOME"]) / "hub").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CKPT = HERE.parent  # folder holding best.ckpt and config.yaml
CACHE = Path(r"D:\tribe_run\cache")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def atlas(out):
    from nilearn import datasets, surface
    d = datasets.fetch_atlas_surf_destrieux()
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    lab = np.concatenate([np.asarray(d["map_left"]), np.asarray(d["map_right"])])
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in d["labels"]]
    cl, fl = surface.load_surf_mesh(fs["infl_left"])
    cr, fr = surface.load_surf_mesh(fs["infl_right"])
    np.savez_compressed(out / "atlas.npz", labels=lab, names=np.array(names),
                        coords_left=cl, faces_left=fl, coords_right=cr, faces_right=fr)


def padded_copy(video):
    """A square, letterboxed copy of the video (black bars), 1080x1080, same audio."""
    import subprocess
    import imageio_ffmpeg
    dst = HERE / "videos" / "padded" / video.name
    if dst.exists():
        return dst
    dst.parent.mkdir(exist_ok=True)
    log("Padding to square:", video.name)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
                    "-vf", "pad='max(iw,ih)':'max(iw,ih)':(ow-iw)/2:(oh-ih)/2:color=black,scale=1080:1080",
                    "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "copy",
                    str(dst)], check=True)
    return dst


def windows_safe_locks():
    """exca checks whether the run that holds a cache lock is still alive with os.kill(pid, 0). On
    Windows that call terminates a live process, and a dead PID raises OSError (WinError 87) instead
    of ProcessLookupError, so one killed run made every later run crash. Ask Windows instead."""
    if sys.platform != "win32":
        return
    try:
        from exca.cachedict import inflight
    except Exception:
        return
    import ctypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    def alive(pid):
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5  # access denied means it exists; otherwise it is gone
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))
        k32.CloseHandle(ctypes.c_void_p(h))
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    inflight._is_pid_alive = alive


def main():
    windows_safe_locks()
    import torch
    from tribev2.demo_utils import TribeModel, get_audio_and_text_events

    if sys.platform == "win32":  # config.yaml was saved on Linux and stores PosixPath objects
        import pathlib
        pathlib.PosixPath = pathlib.WindowsPath

    log("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none, using CPU (slow)")
    args = sys.argv[1:]
    pad = "--pad" in args
    vids = [Path(a) for a in args if a != "--pad"] or sorted(
        p for p in (HERE / "videos").iterdir() if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".avi"})
    if not vids:
        log("No videos found in", HERE / "videos")
        return
    log("Loading TRIBE v2 from", CKPT)
    model = TribeModel.from_pretrained(str(CKPT), cache_folder=CACHE,
                                       config_update={"data.features_to_use": ["audio", "video"]})
    for v in vids:
        out = HERE / "out" / (v.stem + " pad" if pad else v.stem)
        out.mkdir(parents=True, exist_ok=True)
        try:
            t0 = time.time()
            log("Video:", v.name)
            src = padded_copy(v) if pad else v
            ev = pd.DataFrame([{"type": "Video", "filepath": str(src), "start": 0,
                                "timeline": "default", "subject": "default"}])
            df = get_audio_and_text_events(ev, audio_only=True)
            preds, segs = model.predict(events=df)
            def num(x):
                try:
                    return float(x)
                except Exception:
                    return None
            times = [num(getattr(s, "start", None)) for s in segs]
            np.save(out / "preds.npy", preds.astype(np.float32))
            (out / "times.json").write_text(json.dumps({
                "times": times, "TR": float(model.data.TR), "video": v.name,
                "model_input": str(src), "padded": pad,
                "note": "Row k = predicted response to what is on screen during second k. The 5 s "
                        "haemodynamic lag is already removed (config data.neuro.offset = 5). Values are "
                        "z-scored BOLD units for the average subject. Video and audio only; text branch off."}))
            if not (out / "atlas.npz").exists():
                atlas(out)
            log(f"Saved {preds.shape} to {out} in {time.time() - t0:.0f} s")
        except Exception:
            log("FAILED on", v.name)
            (out / "error.txt").write_text(traceback.format_exc())
            traceback.print_exc()


if __name__ == "__main__":
    main()
