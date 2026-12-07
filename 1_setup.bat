@echo off
setlocal
rem One-time setup for running TRIBE v2 on your own reels.
rem Everything big goes to D:\tribe_run (Python env, downloaded models). About 10 GB.
set "HERE=%~dp0"
set "BASE=D:\tribe_run"
set "ENV=%BASE%\env"
set "LOG=%HERE%setup_log.txt"
if not exist "%BASE%" mkdir "%BASE%"
echo ==== setup started %date% %time% > "%LOG%"
echo [1/5] Checking the graphics card...
echo ---- nvidia-smi >> "%LOG%"
nvidia-smi >> "%LOG%" 2>&1
echo [2/5] Getting the uv installer tool...
where uv >nul 2>&1
if errorlevel 1 powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex" >> "%LOG%" 2>&1
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
echo [3/5] Making a separate Python 3.12 just for this...
uv venv "%ENV%" --python 3.12 >> "%LOG%" 2>&1
echo [4/5] Installing PyTorch with GPU support (big download, a few minutes)...
uv pip install --python "%ENV%\Scripts\python.exe" torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 >> "%LOG%" 2>&1
echo [5/5] Installing TRIBE v2 code...
uv pip install --python "%ENV%\Scripts\python.exe" "%HERE%code[plotting]" >> "%LOG%" 2>&1
echo ---- check >> "%LOG%"
"%ENV%\Scripts\python.exe" -c "import torch,tribev2;print('TORCH',torch.__version__,'CUDA',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-',round(torch.cuda.get_device_properties(0).total_memory/2**30,1) if torch.cuda.is_available() else 0,'GB')" >> "%LOG%" 2>&1
echo ==== setup finished %date% %time% >> "%LOG%"
echo.
echo Done. You can close this window and tell Claude.
pause
