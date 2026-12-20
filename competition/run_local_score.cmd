@echo off
cd /d "%~dp0"
set "PY=python"
"%PY%" local_score.py || goto failed
"%PY%" replay_score.py || goto failed
echo Results: fusion\local_score
pause
exit /b 0
:failed
echo Validation failed
pause
exit /b 1
