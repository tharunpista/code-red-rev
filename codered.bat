@echo off
rem One command: sets up on the first run, then opens the one-robot demo.  codered.bat [layout_seed]     NOT TESTED ON WINDOWS
setlocal
set "PY=%~dp0third_party\IsaacLab\.venv\Scripts\python.exe"
if defined CODERED_PYTHON set "PY=%CODERED_PYTHON%"
if not exist "%PY%" (
    call "%~dp0setup.bat" || exit /b 1
)
"%PY%" -c "import pinocchio, pink, daqp"
if errorlevel 1 (
    echo The arm control libraries are missing on this Python, so the robot cannot move. See README.md, "Windows". 1>&2
    exit /b 1
)
set "seed=%~1"
if "%seed%"=="" set "seed=9002"
rem running this means you accept NVIDIA's Isaac Sim licence, which you read at setup
set "OMNI_KIT_ACCEPT_EULA=YES"
set "PYTHONUNBUFFERED=1"
cd /d "%~dp0sim" || exit /b 1
"%PY%" -u record_front.py --play --seeds %seed% %seed%
