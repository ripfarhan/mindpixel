# Reel Simulator

Upload a short video and get a second-by-second read on whether it holds attention: a predicted brain response, a simulated audience, the flat or boring stretches, sudden drops, and an overall score with a rough "chance it works".

It runs locally on a Windows PC with an NVIDIA GPU. The brain predictions come from Meta's [TRIBE v2](https://huggingface.co/facebook/tribev2) model, which predicts average-person fMRI responses on the cortex from video and audio.

## What you get per video

- **Score and verdict:** strict on purpose, a weighted mix of four parts.
  - **Opening (30%):** the first second, measured from the file (movement, a cut or burst of movement, sound from frame one, first-frame light and contrast), plus the predicted brain response at 4–7 s.
  - **Brain (30%):** predicted engagement, 60% the average and 40% the weakest 5 seconds, so a dead stretch can't hide in an average.
  - **Audience (25%):** simulated average watch share.
  - **Craft (15%):** flat stretches, drops, long shots, loudness and similar.

  The bands are Strong 80+, Promising 65+, Mixed 50+ and Weak 35+. Real problems cap the verdict: one serious problem holds it at Promising, two at Mixed, a critical one at Weak.
- **Chance it beats your median reel, for reels you haven't posted yet:** at first a rough estimate from the score, kept between 25% and 75% with a range, and labelled as not learned from your data. Upload 8+ reels you have already posted and enter their Insights numbers once. When the model fitted on them predicts reels it hasn't seen with AUC 0.65 or better, every new reel gets a chance learned from your account.
- **Real results:** each report has a box for the reel's Instagram Insights numbers (views, average watch time, skip rate, retention graph points, likes, shares, saves). The page shows predicted against real, and every save refits the simulator and re-tests it on reels it hasn't seen.
- **Second-by-second charts:** an engagement index (visual, attention, salience and sound/body networks, minus the mind-wandering network), simulated audience, brain areas (faces, motion, language, hearing), loudness and movement.
- **What's going wrong:** flat stretches, sudden drops, long shots, silence and weak openings. Each comes with timestamps you can click to jump to, plus a suggested fix. What works is listed too.
- **Part by part:** the video split into segments, each rated strong, ok or weak.
- **3D brain:** plays alongside the video.
- **Media measurements:** cuts, motion, brightness, colour, loudness, tempo, how well cuts land on the beat, and how well the end loops into the start.

## Limits, honestly

- TRIBE v2 predicts the cortex of an *average* viewer. It does not model taste, culture, the caption or the algorithm.
- The first 4 s, the last 3 s and about ±2 s around each 100 s mark are less reliable. They are hatched on the charts.
- The simulated audience and the "chance it works" figure use hand-set rules until you calibrate them with real stats (see below). Treat them as a guess.

## Setup (Windows, NVIDIA GPU with about 16 GB)

1. Put this folder inside a clone of the TRIBE v2 model repo, so that `best.ckpt` and `config.yaml` sit one level up:
   ```
   git clone https://huggingface.co/facebook/tribev2
   ```
2. Put the TRIBE v2 source code in `code\` (the package that provides `tribev2.demo_utils`).
3. Run `1_setup.bat`. It creates a Python 3.12 environment in `D:\tribe_run\env` and installs PyTorch and TRIBE v2. About 10 GB.
4. The first run downloads the video and audio models (about 7 GB) into `D:\tribe_run\hf`.

## Use

- `3_start_simulator.bat` opens http://localhost:8765. Drag in a video. A 30 s reel takes about 4 minutes.
- `2_run_reels.bat` runs every video in `videos\` from the command line.
- `python sim\metrics.py --build-reference "<analysis>" ...` builds your own reference set from finished analyses in `out\`. Until then, `sim\reference.default.json` is used.

## Calibrate with real results

The easiest way is the **Real results** box on each report. Results are saved in `sim\results.json`, which stays on your computer and is in `.gitignore`.

You can also fill in `sim\calibration.csv`, with the columns `video, views, reach, avg_watch_seconds, skip_rate, likes, comments, shares, saves, follows, retention`. Then run:

```
python sim\calibrate.py
```

- **Simulated audience:** fitted once 3 or more reels have a watch time, skip rate or retention points. With 4 or more, it reports how far off it is on reels it hasn't seen, next to how far off the default guesses were.
- **Chance model:** "beats your median views", fitted from 8 reels. It is only shown when its unseen-reel AUC is 0.65 or more.

## Files

| File | What it does |
|---|---|
| `run_reel.py` | Runs TRIBE v2 on a video and saves `out/<name>/preds.npy` |
| `sim/signals.py` | Brain network signals (Yeo 7, Destrieux areas) and media measurements |
| `sim/metrics.py` | Scores, issues, segments and the simulated audience; writes `report.json` |
| `sim/server.py` | Local web server: upload, job queue, reports |
| `sim/simulator.html` | The interface |
| `sim/calibrate.py` | Fits the audience and chance models to real stats |
| `live_view.py`, `live_template.html`, `plot_reel.py` | Standalone 3D viewer and plots |

TRIBE v2 (model and code) is by Meta and under its own licence (CC BY-NC 4.0). It is not included here.
