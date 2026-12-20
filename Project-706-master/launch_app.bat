@echo off
setlocal

REM CSE706 Group 16 - Vehicle Detection and Classification System launcher
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
set "VENV_PY=%REPO_DIR%\.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment not found at:
    echo   %VENV_PY%
    echo Run setup from README.md first ^(python -m venv .venv ^& pip install -r requirements.txt^).
    exit /b 1
)

if not exist "%REPO_DIR%\data\models" (
    echo [WARN] data\models folder not found. Place .pt/.onnx checkpoints there.
)

pushd "%REPO_DIR%"
"%VENV_PY%" "%REPO_DIR%\main.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
popd

if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Application exited with code %EXIT_CODE%.
)

exit /b %EXIT_CODE%
