@echo off
cd /d "%~dp0"
"python" run17.py %*
if errorlevel 1 echo Check errors above.
pause
