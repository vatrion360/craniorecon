@echo off
rem craniorecon: starts the interface; on the first start it creates the Python environment (.venv).
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" if exist ".venv\installed.ok" goto run

echo craniorecon - first start: setting up the Python environment in .venv
echo (needs internet, about 1 GB of packages, 5-15 minutes; done only once)
echo.
if exist "%PY%" goto install
set "BASE="
py -3.12 -c "import sys" >nul 2>&1 && set "BASE=py -3.12"
if not defined BASE (py -3.11 -c "import sys" >nul 2>&1 && set "BASE=py -3.11")
if not defined BASE (python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)" >nul 2>&1 && set "BASE=python")
if not defined BASE goto nopython
echo Python: %BASE%
%BASE% -m venv .venv
if errorlevel 1 goto fail

:install
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo ok> ".venv\installed.ok"
echo.
echo Setup finished, starting craniorecon...
echo.

:run
"%PY%" -m craniorecon.gui
if errorlevel 1 pause
exit /b

:nopython
echo Python 3.11 or 3.12 was not found. Newer versions (3.13, 3.14) do not have all the 3D packages yet.
echo Install Python 3.12 from https://www.python.org/downloads/ - tick 'Add python.exe to PATH' - then start this file again.
pause
exit /b 1

:fail
echo.
echo Setup failed - see the messages above. Check the internet connection and start this file again:
echo the installation resumes where it stopped.
pause
exit /b 1
