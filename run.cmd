@echo off
setlocal
cd /d "%~dp0"
set "PATH=%CD%\.venv;%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%"
set "PYTHONUTF8=1"
".venv\python.exe" lab.py %*
if errorlevel 1 (
    pause
    exit /b 1
)
