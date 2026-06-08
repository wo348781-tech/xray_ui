@echo off
setlocal EnableExtensions

cd /d "%~dp0" || exit /b 1
if not defined PY set "PY=python"

"%PY%" -m pip install "PySide5>=5.15.0"
if errorlevel 1 (
  echo [WARN] PySide5 install failed. Trying PySide6 instead.
  "%PY%" -m pip install "PySide6>=6.5.0"
  if errorlevel 1 exit /b 1
)

"%PY%" -m pip install -r "requirements_pyside5.txt"
