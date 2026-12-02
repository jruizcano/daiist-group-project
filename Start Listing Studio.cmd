@echo off
setlocal
set "STUDIO_PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%STUDIO_PY%" set "STUDIO_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%STUDIO_PY%" set "STUDIO_PY=python"
"%STUDIO_PY%" "%~dp0listing_app.py" --port 8770 --open
if errorlevel 1 pause
