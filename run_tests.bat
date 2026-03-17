@echo off
REM Helper to run the test-suite on Windows.
REM - Creates and activates local virtual environment (.venv) if missing
REM - Installs dependencies if requirements files are present
REM - Runs pytest and returns its exit code

SETLOCAL

REM Ensure we run from the repo root (where this script is located)
cd /d "%~dp0"

REM Create virtual environment if missing
IF NOT EXIST ".venv\Scripts\python.exe" (
echo Creating virtual environment in .venv ...
where py >nul 2>&1
IF %ERRORLEVEL%==0 (
    py -3 -m venv .venv
) ELSE (
    python -m venv .venv
)
IF ERRORLEVEL 1 (
    echo Failed to create virtual environment
    exit /b 1
)
)

REM Activate the virtual environment
IF EXIST ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) ELSE (
    echo Activation script not found: .venv\Scripts\activate.bat
    exit /b 1
)

REM Upgrade pip and install dependencies if files exist
IF EXIST "requirements.txt" (
    echo Installing dependencies from requirements.txt ...
    python -m pip install --upgrade pip
    IF ERRORLEVEL 1 exit /b 1
    python -m pip install -r requirements.txt
    IF ERRORLEVEL 1 exit /b 1
)

IF EXIST "requirements-dev.txt" (
    echo Installing dev dependencies from requirements-dev.txt ...
    python -m pip install -r requirements-dev.txt
    IF ERRORLEVEL 1 exit /b 1
)

REM Run pytest with any extra args passed through
echo Running tests with pytest ...
python -m pytest %*
set "EXITCODE=%ERRORLEVEL%"

ENDLOCAL & exit /b %EXITCODE%
