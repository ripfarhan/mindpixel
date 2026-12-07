"""Wait until the Zostel workspace has analysed every queued reel, then learn from their real views.

Started by resume_tonight.bat. Checks the local server every 2 minutes; when nothing is queued or
running, writes the reels' real Instagram numbers to sim/results.json and calibrates (zostel_results.py
--fit). Gives up after 24 hours.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SIM = Path(__file__).resolve().parent
LOG = SIM / "autofit_log.txt"


def say(*a):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(str, a))
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


start = time.time()
while time.time() - start < 24 * 3600:
    try:
        d = json.loads(urllib.request.urlopen("http://127.0.0.1:8766/api/library", timeout=10).read())
        busy = [j for j in d["jobs"] if j["status"] in ("queued", "running")]
        if not busy and len(d["items"]) >= 8:
            failed = [j["video"] for j in d["jobs"] if j["status"] == "failed"]
            say(f"all done: {len(d['items'])} analysed, {len(failed)} failed {failed}")
            break
    except Exception as e:  # server still starting
        say("waiting for the server:", e)
    time.sleep(120)
else:
    say("gave up after 24 hours")
    sys.exit(1)
r = subprocess.run([sys.executable, "-u", str(SIM / "zostel_results.py"), "--fit"], cwd=str(SIM.parent),
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
say(r.stdout + r.stderr)
