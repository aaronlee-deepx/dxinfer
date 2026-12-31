@echo off
rem Double-click to start the demo set. Options go to demo.ps1, for example: demo.bat -Reset
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0demo.ps1" %*
if errorlevel 1 pause
