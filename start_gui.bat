@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m craniorecon.gui
if errorlevel 1 pause
