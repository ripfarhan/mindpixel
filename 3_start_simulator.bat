@echo off
rem Reel Simulator (Zostel workspace): opens http://localhost:8766 in your browser. Close this window to stop it.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set SIM_PORT=8766
"D:\tribe_run\env\Scripts\python.exe" -u sim\server.py
pause
