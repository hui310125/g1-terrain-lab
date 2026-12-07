@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    call run.cmd demo --policy ppo --surface slick --seed 90000
    exit /b
)
set "PATH=%CD%\.venv;%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%"
set "PYTHONUTF8=1"
".venv\python.exe" ppo.py %*
exit /b %errorlevel%
