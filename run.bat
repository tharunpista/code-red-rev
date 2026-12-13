@echo off
rem run.bat sort|stack [first_seed last_seed] [extra expert.py options]     NOT TESTED ON WINDOWS
setlocal

set "PY=%~dp0third_party\IsaacLab\.venv\Scripts\python.exe"
if defined CODERED_PYTHON set "PY=%CODERED_PYTHON%"
if not exist "%PY%" (
    echo Run setup.bat first. 1>&2
    exit /b 1
)
if not "%OMNI_KIT_ACCEPT_EULA%"=="YES" (
    echo Set OMNI_KIT_ACCEPT_EULA=YES to accept the Isaac Sim licence. 1>&2
    exit /b 1
)
"%PY%" -c "import pinocchio, pink, daqp"
if errorlevel 1 (
    echo Pink IK is not installed for this Python. See README.md, "Windows". 1>&2
    exit /b 1
)

set "task=sort"
if not "%~1"=="" (
    set "task=%~1"
    shift
)
set "first=9000"
set "last=9015"
echo(%~1| findstr /r /x "[0-9][0-9]*" >nul
if errorlevel 1 goto extra
echo(%~2| findstr /r /x "[0-9][0-9]*" >nul
if errorlevel 1 (
    echo give a last seed too 1>&2
    exit /b 1
)
set "first=%~1"
set "last=%~2"
shift
shift

:extra
set "args="
:collect
if "%~1"=="" goto run
set args=%args% %1
shift
goto collect

:run
cd /d "%~dp0sim" || exit /b 1
set "PYTHONUNBUFFERED=1"
"%PY%" -u expert.py --task %task% --seeds %first% %last%%args%
exit /b %ERRORLEVEL%
