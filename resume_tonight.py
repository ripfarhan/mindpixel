"""Resume the paused analysis queues (scheduled: Task Scheduler "Reel Simulator resume", 7 Dec 2026 11 pm).

1. Main simulator (port 8765): started if it is not running; its paused jobs are put back in the queue.
2. Zostel workspace (port 8766): started if not running. It waits while the main simulator is busy,
   then analyses the Zostel training reels.
3. Auto-fit: when the Zostel queue is empty, it learns from the reels' real views (sim/autofit_log.txt).
Log: sim/resume_log.txt
"""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / "reel_run"
PY = r"D:\tribe_run\env\Scripts\python.exe"
LOG = HERE / "sim" / "resume_log.txt"
FLAGS = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW


def say(*a):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(str, a)) + "\n")


def api(port, path, post=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if post else "GET", data=b"" if post else None)
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def up(port):
    try:
        api(port, "/api/library")
        return True
    except Exception:
        return False


def start(cwd, args, port, log):
    if up(port):
        say(f"port {port} already running")
        return
    env = dict(os.environ, PYTHONIOENCODING="utf-8", SIM_PORT=str(port))
    out = open(HERE / "sim" / log, "a", encoding="utf-8")
    subprocess.Popen([PY, "-u", *args], cwd=str(cwd), env=env, stdout=out, stderr=subprocess.STDOUT, creationflags=FLAGS)
    for _ in range(60):
        if up(port):
            say(f"started port {port}")
            return
        time.sleep(2)
    say(f"port {port} did not come up; see sim/{log}")


start(MAIN, ["sim\\server.py", "--no-browser"], 8765, "main_server_log.txt")
try:
    for j in api(8765, "/api/library")["jobs"]:
        if j["status"] == "paused":
            api(8765, f"/api/job/start?id={j['id']}", post=True)
            say("main: resumed", j["video"])
except Exception as e:
    say("main: could not resume paused jobs:", e)
start(HERE, ["sim\\server.py", "--no-browser"], 8766, "server_log.txt")
subprocess.Popen([PY, "-u", str(HERE / "sim" / "zostel_autofit.py")], cwd=str(HERE), stdout=subprocess.DEVNULL,
                 stderr=subprocess.DEVNULL, creationflags=FLAGS, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
say("auto-fit started")
