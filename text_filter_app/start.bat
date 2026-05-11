@echo off
REM Acest folder e doar un redirect. Codul real e in Bebe-PhotoScape-Portable\text_filter_app\
cd /d "%~dp0..\Bebe-PhotoScape-Portable\text_filter_app"
python app.py
if errorlevel 1 pause
