@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
set "rc=%ERRORLEVEL%"
pause
exit /b %rc%
