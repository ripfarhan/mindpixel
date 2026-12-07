"""Reel Simulator: a local web app. Upload a video, TRIBE v2 predicts the average brain response on
the GPU, metrics.py turns it into a report, the page shows it.

Run:  D:\\tribe_run\\env\\Scripts\\python.exe sim\\server.py      then open http://localhost:8765
Only listens on this computer (127.0.0.1).
"""
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

SIM = Path(__file__).resolve().parent
RUN = SIM.parent
VIDEOS, OUT = RUN / "videos", RUN / "out"
VIDEOS.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
DELETED = RUN / "deleted"  # "deleted" analyses go here, not to oblivion
PY = sys.executable
PORT = int(os.environ.get("SIM_PORT", 8765))
GPU_FREE_MB = 10000  # wait for this much free GPU memory before starting TRIBE
SPEED = SIM / "speed.json"  # measured seconds of work per second of video
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

sys.path.insert(0, str(SIM))
import metrics as M  # noqa: E402
import calibrate as C  # noqa: E402
import signals as S  # noqa: E402

LOCK = threading.Lock()
JOBS = []  # dicts, newest last
WAKE = threading.Event()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- jobs
def speed():
    try:
        return json.loads(SPEED.read_text())
    except Exception:
        return {"per_second": 6.0, "fixed": 90.0, "runs": 0}


def gpu_free_mb():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return int(r.stdout.split()[0])
    except Exception:
        return None


JOBS_FILE = SIM / "jobs.json"


def save_jobs():
    """Called with LOCK held. Unfinished jobs survive a restart."""
    try:
        keep = [j for j in JOBS if j["status"] in ("queued", "running")]
        done = [j for j in JOBS if j["status"] not in ("queued", "running")][-30:]
        JOBS_FILE.write_text(json.dumps(sorted(keep + done, key=lambda j: j["created"]), indent=1))
    except OSError:
        pass


def load_jobs():
    try:
        saved = json.loads(JOBS_FILE.read_text())
    except Exception:
        return
    for j in saved:
        if j["status"] in ("queued", "running") and (VIDEOS / j["video"]).exists():
            j.update(status="queued", stage="Queued (resumed after restart)", detail="")
            j.pop("started", None)
        JOBS.append(j)
    save_jobs()


def set_job(job, **kw):
    with LOCK:
        job.update(kw)
        if set(kw) - {"detail"}:
            save_jobs()


def main_busy():
    """True while the main Reel Simulator (port 8765) has a job running or queued: one TRIBE run at a
    time on the GPU is faster overall than two fighting over it."""
    import urllib.request
    try:
        d = json.loads(urllib.request.urlopen("http://127.0.0.1:8765/api/library", timeout=5).read())
        return any(j["status"] in ("running", "queued") for j in d.get("jobs", []))
    except Exception:
        return False


def run_job(job):
    video = VIDEOS / job["video"]
    info = S.probe(video)
    pad = not (abs(info["width"] - info["height"]) <= 0.02 * max(info["width"], 1))
    name = video.stem + (" pad" if pad else "")
    sp = speed()
    set_job(job, name=name, duration=info["duration"], padded=pad,
            estimate=sp["fixed"] + sp["per_second"] * info["duration"])
    while True:  # wait for the GPU (Blender renders can fill it); the main simulator goes first
        if main_busy():
            set_job(job, stage="Waiting for the GPU", detail="the main simulator (port 8765) is analysing; it goes first")
            time.sleep(15)
            continue
        free = gpu_free_mb()
        if free is None or free >= GPU_FREE_MB:
            break
        set_job(job, stage="Waiting for the GPU", detail=f"{free / 1024:.1f} GB free, need {GPU_FREE_MB / 1024:.0f} GB")
        time.sleep(15)
    set_job(job, stage="Predicting brain response (TRIBE v2)", detail="loading the model", started=time.time())
    args = [PY, "-u", str(RUN / "run_reel.py")] + (["--pad"] if pad else []) + [str(video)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.Popen(args, cwd=RUN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", env=env)
    tail = []
    for raw in p.stdout:
        for line in re.split(r"[\r\n]", raw):
            line = line.strip()
            if line:
                tail = (tail + [line])[-40:]
                set_job(job, detail=line[-160:])
    p.wait()
    out = OUT / name
    if p.returncode or not (out / "preds.npy").exists():
        err = (out / "error.txt").read_text() if (out / "error.txt").exists() else "\n".join(tail)
        raise RuntimeError(err[-1500:])
    took = time.time() - job["started"]
    sp = speed()
    runs = sp["runs"] + 1
    sp["per_second"] = (sp["per_second"] * min(sp["runs"], 5) + max(1.0, (took - sp["fixed"]) / max(info["duration"], 1))) / (min(sp["runs"], 5) + 1)
    sp["runs"] = runs
    SPEED.write_text(json.dumps(sp))
    set_job(job, stage="Measuring the edit, sound and picture", detail="")
    rescore([out])


def rescore(folders=None):
    """Score in a fresh process, so reports always use the current metrics.py (no restart needed)."""
    r = subprocess.run([PY, str(SIM / "metrics.py"), *map(str, folders or [])], cwd=str(RUN),
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if r.returncode:
        raise RuntimeError("Scoring failed: " + r.stderr[-800:])


def worker():
    while True:
        WAKE.wait(5)
        WAKE.clear()
        while True:
            with LOCK:
                job = next((j for j in JOBS if j["status"] == "queued"), None)
                if job:
                    job["status"] = "running"
                    save_jobs()
            if not job:
                break
            try:
                log("job", job["video"])
                run_job(job)
                set_job(job, status="done", stage="Done", finished=time.time())
                log("done", job["name"])
            except Exception as e:
                traceback.print_exc()
                set_job(job, status="failed", stage="Failed", detail=str(e)[-600:], finished=time.time())


# ---------------------------------------------------------------- library
def library():
    items = []
    for d in M.all_analyses():
        r = d / "report.json"
        if not r.exists():
            continue
        rep = json.loads(r.read_text())
        items.append({"name": d.name, "video": rep["video"], "duration": rep["duration"],
                      "scores": rep["scores"], "verdict": rep["verdict"], "chance": rep["chance"],
                      "calibrated": rep["calibrated"], "mtime": r.stat().st_mtime,
                      "thumb": f"/out/{quote(d.name)}/thumb.jpg" if (d / "thumb.jpg").exists() else None,
                      "values": {m["key"]: m["value"] for m in rep["metrics"] if m["value"] is not None}})
    items.sort(key=lambda x: -(OUT / x["name"] / "preds.npy").stat().st_mtime)
    return items


CAL = {"running": False, "again": False, "log": []}


def calibrate_bg():
    """Refit on all real results in the background; if more results arrive meanwhile, run again."""
    with LOCK:
        if CAL["running"]:
            CAL["again"] = True
            return
        CAL.update(running=True, again=False, log=[])
    try:
        while True:
            pr = subprocess.Popen([PY, "-u", str(SIM / "calibrate.py")], cwd=str(RUN), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            for line in pr.stdout:  # fresh process: always the current calibrate.py and metrics.py
                line = line.strip()
                if line and "frame size" not in line and "Warning" not in line:
                    CAL["log"].append(line)
                    log("calibrate:", line)
            if pr.wait():
                CAL["log"].append("Calibration failed; see the server window.")
            with LOCK:
                if not CAL["again"]:
                    break
                CAL.update(again=False, log=[])
    except Exception:
        CAL["log"].append("Calibration failed: " + traceback.format_exc()[-400:])
        traceback.print_exc()
    finally:
        CAL["running"] = False


def calibration_summary():
    try:
        c = json.loads(M.CALIBRATION.read_text(encoding="utf-8-sig"))
    except Exception:
        c = {}
    keys = ["n", "trusted", "loo_auc", "loo_accuracy", "median", "audience_n", "audience_loo_error_s",
            "audience_loo_skip_error", "audience_default_error_s", "audience_default_skip_error",
            "model", "target", "candidates", "drivers", "drivers_target", "drivers_n"]
    return {k: c.get(k) for k in keys} | {"fitted_audience": "audience" in c, "min_chance": C.MIN_CHANCE, "min_auc": C.MIN_AUC}


def delete_analysis(name):
    """Move an analysis (report, brain data), its video and its real results to deleted/<time> <name>/.
    Nothing is erased: move the folders back to restore it. The video stays if another analysis uses it."""
    d = OUT / name
    if not (d / "times.json").exists() or d.resolve().parent != OUT.resolve():
        raise ValueError("No analysis with that name.")
    with LOCK:
        if any(j.get("name") == name and j["status"] == "running" for j in JOBS):
            raise ValueError("It is being analysed right now; wait for it to finish.")
    video = json.loads((d / "times.json").read_text()).get("video")
    dest = DELETED / (time.strftime("%Y-%m-%d %H%M%S ") + name)
    dest.mkdir(parents=True)
    shutil.move(str(d), str(dest / "analysis"))
    others = [o for o in OUT.iterdir() if (o / "times.json").exists()
              and json.loads((o / "times.json").read_text()).get("video") == video]
    if video and not others:
        for src in (VIDEOS / video, VIDEOS / "padded" / video):
            if src.is_file():
                shutil.move(str(src), str(dest / (("padded " if src.parent.name == "padded" else "") + src.name)))
    with LOCK:
        res = C.load_results()
        if name in res:
            (dest / "results.json").write_text(json.dumps({name: res.pop(name)}, indent=1), encoding="utf-8")
            C.RESULTS.write_text(json.dumps(res, indent=1), encoding="utf-8")
            threading.Thread(target=calibrate_bg, daemon=True).start()
        JOBS[:] = [j for j in JOBS if j.get("name") != name]
        save_jobs()
    log("deleted", name, "->", dest)
    return dest


MESH = None


def mesh():
    global MESH
    if MESH is None:
        f = SIM / "mesh.json"
        if not f.exists():
            sys.path.insert(0, str(RUN))
            import live_view
            f.write_text(json.dumps(live_view.mesh()))
        MESH = f.read_bytes()
    return MESH


def safe_name(name):
    stem, ext = os.path.splitext(os.path.basename(name))
    stem = re.sub(r"[^\w\- .()]+", "_", stem).strip(" .") or "video"
    ext = ext.lower() if ext.lower() in VIDEO_EXT else ".mp4"
    cand, i = stem + ext, 2
    while (VIDEOS / cand).exists() or (OUT / (Path(cand).stem)).exists() or (OUT / (Path(cand).stem + " pad")).exists():
        cand, i = f"{stem} ({i}){ext}", i + 1
    return cand


# ---------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, body=b"", ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def file(self, path, base):
        try:
            path = path.resolve()
            path.relative_to(base.resolve())
        except Exception:
            return self.send(403, "forbidden", "text/plain")
        if not path.is_file():
            return self.send(404, "not found", "text/plain")
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = size - int(m.group(2))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlparse(self.path)
        p = unquote(url.path)
        if p in ("/", "/index.html"):
            return self.file(SIM / "simulator.html", SIM)
        if p == "/api/library":
            with LOCK:
                jobs = [dict(j) for j in JOBS]
            now = time.time()
            for j in jobs:
                if j.get("started") and j["status"] == "running":
                    j["elapsed"] = now - j["started"]
            return self.send(200, {"items": library(), "jobs": jobs,
                                   "reference": M.load_reference()["_videos"], "results": C.load_results(),
                                   "calibration": calibration_summary(), "calibrating": CAL["running"],
                                   "cal_log": CAL["log"][-6:]})
        if p == "/api/mesh":
            return self.send(200, mesh())
        if p.startswith("/videos/"):
            return self.file(VIDEOS / p[len("/videos/"):], VIDEOS)
        if p.startswith("/out/"):
            rel = p[len("/out/"):]
            if not rel.endswith((".json", ".bin", ".jpg", ".png", ".csv")):
                return self.send(403, "forbidden", "text/plain")
            return self.file(OUT / rel, OUT)
        return self.send(404, "not found", "text/plain")

    def do_POST(self):
        p = unquote(urlparse(self.path).path)
        if p == "/api/upload":
            n = int(self.headers.get("Content-Length", 0))
            raw = unquote(self.headers.get("X-Filename", "video.mp4"))
            if Path(raw).suffix.lower() not in VIDEO_EXT:
                self.rfile.read(n)
                return self.send(400, {"error": "Please upload a video file (mp4, mov, webm, mkv, avi, m4v)."})
            name = safe_name(raw)
            tmp = VIDEOS / (name + ".part")
            with open(tmp, "wb") as f:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            if left:
                tmp.unlink(missing_ok=True)
                return self.send(400, {"error": "Upload was cut off."})
            tmp.rename(VIDEOS / name)
            info = S.probe(VIDEOS / name)
            if not info["duration"] or not info["width"]:
                (VIDEOS / name).unlink(missing_ok=True)
                return self.send(400, {"error": "Could not read that file as a video."})
            job = {"id": f"{time.time():.3f}", "video": name, "status": "queued", "stage": "Queued", "detail": "",
                   "created": time.time(), "duration": info["duration"]}
            with LOCK:
                JOBS.append(job)
                save_jobs()
            WAKE.set()
            log("uploaded", name, f"{n / 1e6:.1f} MB")
            return self.send(200, job)
        if p == "/api/enqueue":  # queue a video already inside videos/ (e.g. videos/zostel_train/x.mp4)
            rel = unquote(urlparse(self.path).query.partition("video=")[2])
            src = (VIDEOS / rel).resolve()
            if VIDEOS.resolve() not in src.parents or src.suffix.lower() not in VIDEO_EXT or not src.exists():
                return self.send(400, {"error": "No such video inside videos/."})
            rel = src.relative_to(VIDEOS.resolve()).as_posix()
            with LOCK:
                if any(j["video"] == rel and j["status"] in ("queued", "running", "done") for j in JOBS) or \
                        any((OUT / (src.stem + s) / "report.json").exists() for s in ("", " pad")):
                    return self.send(200, {"skipped": rel})
                job = {"id": f"{time.time():.3f}", "video": rel, "status": "queued", "stage": "Queued", "detail": "",
                       "created": time.time(), "duration": S.probe(src)["duration"]}
                JOBS.append(job)
                save_jobs()
            WAKE.set()
            return self.send(200, job)
        if p == "/api/results":
            name = unquote(urlparse(self.path).query.partition("name=")[2])
            if not (OUT / name / "report.json").exists():
                return self.send(400, {"error": "No analysis with that name."})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self.send(400, {"error": "Bad data."})
            clean = {k: C.num(body.get(k)) for k in C.FIELDS if C.num(body.get(k)) is not None}
            if body.get("retention"):
                pts = C.parse_retention(body["retention"])
                if not pts:
                    return self.send(400, {"error": "Retention: write pairs like 3 62, 10 40 (seconds, % still watching)."})
                clean["retention"] = [[t, round(q * 100, 1)] for t, q in pts]
            if clean.get("skip_rate") is not None and not 0 <= clean["skip_rate"] <= 100:
                return self.send(400, {"error": "Skip rate is a percentage, 0-100."})
            with LOCK:
                res = C.load_results()
                if clean:
                    res[name] = clean
                else:
                    res.pop(name, None)
                C.RESULTS.write_text(json.dumps(res, indent=1), encoding="utf-8")
            threading.Thread(target=calibrate_bg, daemon=True).start()
            return self.send(200, {"ok": True, "saved": clean})
        if p == "/api/delete":
            name = unquote(urlparse(self.path).query.partition("name=")[2])
            try:
                dest = delete_analysis(name)
            except (ValueError, OSError) as e:
                return self.send(400, {"error": str(e)})
            return self.send(200, {"ok": True, "moved_to": str(dest)})
        if p == "/api/rescore":
            threading.Thread(target=rescore, daemon=True).start()
            return self.send(200, {"ok": True})
        if p in ("/api/job/remove", "/api/job/start"):
            jid = unquote(urlparse(self.path).query.partition("id=")[2])
            with LOCK:
                job = next((j for j in JOBS if j["id"] == jid), None)
                if not job or job["status"] == "running":
                    return self.send(400, {"error": "Can't change a job that is running or gone."})
                if p.endswith("remove"):
                    JOBS.remove(job)  # only the queue entry; the video file stays in videos\
                else:
                    job.update(status="queued", stage="Queued", detail="")
                save_jobs()
            WAKE.set()
            return self.send(200, {"ok": True})
        return self.send(404, "not found", "text/plain")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return  # the browser dropped a video range request while seeking: normal
        super().handle_error(request, client_address)


def main():
    VIDEOS.mkdir(exist_ok=True)
    for f in VIDEOS.glob("*.part"):
        f.unlink(missing_ok=True)
    load_jobs()
    missing = [d for d in M.all_analyses() if not (d / "report.json").exists()]
    if missing:
        log("scoring", len(missing), "analyses without a report")
        rescore(missing)
    threading.Thread(target=worker, daemon=True).start()
    srv = Server(("127.0.0.1", PORT), Handler)
    WAKE.set()
    log(f"Reel Simulator on http://localhost:{PORT}  (Ctrl+C to stop)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://localhost:{PORT}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
