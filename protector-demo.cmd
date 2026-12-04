@echo off
setlocal
cd /d "%~dp0"
echo 80 mm straight edge - seed 2001
call run.cmd demo --surface cable-step --seed 2001
if errorlevel 1 exit /b 1
echo 80 mm ramp - same seed, same policy
call run.cmd demo --surface cable-ramp --seed 2001
if errorlevel 1 exit /b 1
