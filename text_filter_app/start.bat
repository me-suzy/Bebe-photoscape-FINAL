@echo off
setlocal
cd /d "%~dp0"
set "BEBE_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%BEBE_PYTHON%" set "BEBE_PYTHON=%LOCALAPPDATA%\BebeTextFilter\venv\Scripts\python.exe"
if not exist "%BEBE_PYTHON%" set "BEBE_PYTHON=python"
"%BEBE_PYTHON%" app.py
if errorlevel 1 pause
