# Reel Simulator

Upload a short video and get a second-by-second read on whether it holds attention: a predicted brain response, a simulated audience, the flat or boring stretches, sudden drops, and an overall score with a rough "chance it works".

It runs locally on a Windows PC with an NVIDIA GPU. The brain predictions come from Meta's [TRIBE v2](https://huggingface.co/facebook/tribev2) model, which predicts average-person fMRI responses on the cortex from video and audio.

## What you get per video

- **Score and verdict:** a weighted mix of four parts.
  - **Brain (35%):** how locked-on the predicted brain is.
  - **Hook (25%):** the first 3 seconds.
  - **Retention (25%):** simulated average watch share.
  - **Craft (15%):** flat stretches, drops, long shots, loudness and similar.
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

Fill in `sim\calibration.csv` with your posted reels and their stats. The columns are: `video, views, avg_watch_seconds, skip_rate, likes, shares, saves, comments`.

Then run:

```
python sim\calibrate.py --target views
```

It fits the audience model once 5 or more reels have watch time, and the chance model once 8 or more have stats. It prints leave-one-out accuracy, so you can see whether the chance figure is worth trusting.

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
