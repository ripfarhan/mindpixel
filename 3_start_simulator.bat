@echo off
rem Reel Simulator: opens http://localhost:8765 in your browser. Close this window to stop it.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
"D:\tribe_run\env\Scripts\python.exe" -u sim\server.py
pause
