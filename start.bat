@echo off
setlocal
cd /d "%~dp0"
title Chest X-ray project
set "PYTHONUTF8=1"
set "CHECK=import src, fastapi, uvicorn, multipart, prometheus_client, onnxruntime, mlflow, pandas, scipy, psutil, requests, PIL, yaml"

rem Already running? Just open the page.
curl -s -o nul -m 3 http://localhost:8000/health && (
  start "" http://localhost:8000
  exit /b 0
)

rem 1. A project environment made by an earlier run, 2. the Python on this computer.
set "PY="
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "%CHECK%" >nul 2>nul && set "PY=.venv\Scripts\python.exe"
)
if not defined PY python -c "%CHECK%" >nul 2>nul && set "PY=python"
if defined PY goto run

echo First start: installing what the project needs. This can take several minutes.
set "BASE="
for %%V in (3.13 3.12 3.11) do if not defined BASE py -%%V -c "import venv" >nul 2>nul && set "BASE=py -%%V"
if not defined BASE python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && set "BASE=python"
if not defined BASE (
  echo Python 3.11 or newer is needed. Install it from https://www.python.org/downloads/ and run start.bat again.
  goto failed
)
if not exist ".venv\Scripts\python.exe" %BASE% -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements-app.txt mlflow==3.12.0 || goto failed
".venv\Scripts\python.exe" -m pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cpu || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements-dl.txt || goto failed
set "PY=.venv\Scripts\python.exe"

:run
echo Starting on http://localhost:8000
echo Keep this window open while you use the site. Close it to stop.
"%PY%" app\run.py --open
rem A crash gives a negative code, which "if errorlevel 1" would miss.
if not "%errorlevel%"=="0" goto failed
exit /b 0

:failed
echo.
echo The project could not start. The message above says why.
pause
exit /b 1
