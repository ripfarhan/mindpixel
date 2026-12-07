"""Queue downloaded Zostel training reels into the Zostel workspace simulator as they arrive.

Each videos/zostel_train/<code>.mp4 is hard-linked to videos/<code>.mp4 (no extra disk space) and queued
via the local server. Runs until every reel listed in sim/ig/train_pick.json is queued, or until no
new file has appeared for 15 minutes.
"""
import json
import os
import time
import urllib.request
from pathlib import Path

SIM = Path(__file__).resolve().parent
VIDEOS = SIM.parent / "videos"
TRAIN = VIDEOS / "zostel_train"
PORT = int(os.environ.get("SIM_PORT", 8766))

want = [r["code"] for r in json.loads((SIM / "ig" / "train_pick.json").read_text())]
done, idle_since = set(), time.time()
while len(done) < len(want) and time.time() - idle_since < 900:
    for code in want:
        src = TRAIN / f"{code}.mp4"
        if code in done or not src.exists() or (TRAIN / f"{code}.mp4.part").exists():
            continue
        dst = VIDEOS / f"{code}.mp4"
        if not dst.exists():
            os.link(src, dst)
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/enqueue?video={code}.mp4", method="POST", data=b"")
        try:
            print(code, urllib.request.urlopen(req, timeout=30).read().decode()[:80], flush=True)
        except OSError as e:  # server restarting: try again next round
            print(code, "not queued yet:", e, flush=True)
            continue
        done.add(code)
        idle_since = time.time()
    time.sleep(20)
print(f"queued {len(done)} of {len(want)}", flush=True)
