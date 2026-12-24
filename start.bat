@echo off
rem EduDiff one-click launcher (Windows). Creates/checks the project-local .venv.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
if errorlevel 1 goto fail
if not exist .venv\installed.txt (
  if not exist ".cache\pip" mkdir ".cache\pip"
  if not exist ".cache\tmp" mkdir ".cache\tmp"
  set "PIP_CACHE_DIR=%~dp0.cache\pip"
  set "TMP=%~dp0.cache\tmp"
  set "TEMP=%~dp0.cache\tmp"
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto fail
  echo Installed>.venv\installed.txt
)
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python (3.10+), dependencies and network. Dependencies are installed into the project .venv only.
pause
exit /b 1
