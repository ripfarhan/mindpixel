"""Write the Zostel training reels' real Instagram numbers into sim/results.json, then recalibrate.

Views come from the account's Reels grid (sim/ig/zostel_views.json, read in Chrome). rel_views is a
reel's views divided by the median of the 30 reels posted around it, so the account's growth over the
years does not make older reels look like flops. Likes, comments, length and post date come from the
.info.json files saved next to each download. Only reels that have a finished analysis are written.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))
import calibrate as C  # noqa: E402

TRAIN = SIM.parent / "videos" / "zostel_train"


def main():
    pick = {r["code"]: r for r in json.loads((SIM / "ig" / "train_pick.json").read_text())}
    results = C.load_results()
    n = 0
    for code, r in pick.items():
        if C.find(code) is None:
            continue
        info = {}
        f = TRAIN / f"{code}.info.json"
        if f.exists():
            info = json.loads(f.read_text(encoding="utf-8"))
        ts = info.get("timestamp")
        results[code] = {
            "views": r["views"], "rel_views": r["rel"], "group": r["group"],
            "likes": info.get("like_count"), "comments": info.get("comment_count"),
            "posted": datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d") if ts else None,
            "url": f"https://www.instagram.com/reel/{code}/", "source": "zostel public grid + yt-dlp",
        }
        n += 1
    C.RESULTS.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"{n} Zostel reels with real numbers written to {C.RESULTS.name}")
    if "--fit" in sys.argv:
        C.run()


if __name__ == "__main__":
    main()
