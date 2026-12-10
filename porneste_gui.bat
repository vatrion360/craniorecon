@echo off
rem craniorecon: porneste interfata; la prima pornire creeaza mediul Python (.venv).
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" if exist ".venv\installed.ok" goto run

echo craniorecon - prima pornire: se pregateste mediul Python in .venv
echo (e nevoie de internet, aprox. 1 GB de pachete, 5-15 minute; se face o singura data)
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
echo Instalare terminata, porneste craniorecon...
echo.

:run
"%PY%" -m craniorecon.gui
if errorlevel 1 pause
exit /b

:nopython
echo Nu am gasit Python 3.11 sau 3.12. Versiunile noi (3.13, 3.14) nu au inca toate pachetele 3D.
echo Instaleaza Python 3.12 de pe https://www.python.org/downloads/ - bifeaza 'Add python.exe to PATH' - apoi porneste din nou acest fisier.
pause
exit /b 1

:fail
echo.
echo Instalarea a esuat - vezi mesajele de mai sus. Verifica legatura la internet si porneste din nou acest fisier:
echo instalarea continua de unde a ramas.
pause
exit /b 1
