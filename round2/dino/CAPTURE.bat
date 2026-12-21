@echo off
rem SIITec round 2: window to photograph the printed cards and post them to the team chat (#captures).
rem Keep capture_gui.py, capture.py and siitec_io.py in the same folder as this file. Close the round-2 notebook first.
chcp 65001 >nul
net session >nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
cd /d "%~dp0"
set "PY=C:\Users\siitec\siitec\round2-env\Scripts\python.exe"
if not exist "%PY%" (
  echo [X] ไม่พบ %PY%  ให้ทีมติดตั้ง round2-env บนเครื่องนี้ก่อน
  pause
  exit /b 1
)
"%PY%" capture_gui.py --chat --name %COMPUTERNAME%
if errorlevel 1 pause
