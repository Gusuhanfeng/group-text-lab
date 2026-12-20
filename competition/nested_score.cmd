@echo off
cd /d "%~dp0"
"python" run18.py %*
if errorlevel 1 echo Validation failed.
pause
