@echo off
setlocal
rem Runs TRIBE v2 on every video in the "videos" folder (or on videos dropped onto this file).
set "HERE=%~dp0"
set "HF_HOME=D:\tribe_run\hf"
set "PYTHONUTF8=1"
echo Running TRIBE v2. The first run downloads the video and audio models (about 7 GB).
"D:\tribe_run\env\Scripts\python.exe" "%HERE%run_reel.py" %* 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%HERE%run_log.txt'"
echo.
echo Done. You can close this window and tell Claude.
pause
