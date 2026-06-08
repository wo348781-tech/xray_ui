@echo off
setlocal EnableExtensions

cd /d "%~dp0" || exit /b 1
if not defined PY set "PY=python"

"%PY%" "xray_landmark_pyside5.py"
