@echo off
setlocal
REM -------------------------------------------------------------
REM  WSI Align & Analyse - universal Windows launcher
REM -------------------------------------------------------------

set "VENV_PYTHON=.venv\Scripts\python.exe"
set "DEPS_STAMP=.venv\.deps_installed"

REM 0. Change directory to the script location (project root)
cd /d "%~dp0"
if errorlevel 1 (
    echo [ERROR] Failed to change directory to the project root.
    echo [HINT] Script location: %~dp0
    goto :end
)

REM 1. Locate Python: try "py" first, then "python"
set "PY_CMD="

where py >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py"
) else (
    where python >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=python"
    )
)

if not defined PY_CMD (
    echo [ERROR] Python was not found in PATH.
    echo [HINT] Install Python 3.10+ and enable the "Add python.exe to PATH" option.
    echo [HINT] Or install the Python Launcher for Windows so the ^`py^` command is available.
    goto :end
)

echo [INFO] Found Python launcher: %PY_CMD%

REM 2. Create virtual environment if it does not exist
if not exist "%VENV_PYTHON%" (
    echo [INFO] Creating virtual environment...
    %PY_CMD% -m venv .venv || (
        echo [ERROR] Failed to create virtual environment.
        echo [HINT] Make sure the selected Python installation includes the venv module.
        goto :end
    )
    echo [INFO] Virtual environment created.
)

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment is missing after creation.
    echo [HINT] Expected file: %VENV_PYTHON%
    goto :end
)

REM 3. Activate virtual environment
if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment Python executable not found.
    echo [HINT] Expected file: %VENV_PYTHON%
    goto :end
)

REM 4. Install dependencies from requirements.txt only when needed
if exist "requirements.txt" (
    set "NEED_PIP_INSTALL=1"
    if exist "%DEPS_STAMP%" (
        python -c "import os, sys; sys.exit(0 if os.path.getmtime(r'.venv\\.deps_installed') >= os.path.getmtime('requirements.txt') else 1)"
        if not errorlevel 1 set "NEED_PIP_INSTALL="
    )

    if defined NEED_PIP_INSTALL (
        echo [INFO] Installing dependencies from requirements.txt ...
        "%VENV_PYTHON%" -m pip install --disable-pip-version-check -r requirements.txt
        if errorlevel 1 (
            echo [ERROR] pip install failed.
            echo [HINT] Close any running app, Python process, IDE terminal, or Explorer preview that may be using files from .venv.
            echo [HINT] This error often happens when cv2.pyd is locked by another Python process.
            goto :end
        )
        type nul > "%DEPS_STAMP%"
        echo [INFO] Dependencies are up to date.
    ) else (
        echo [INFO] requirements.txt unchanged - skipping pip install.
    )
) else (
    echo [WARN] requirements.txt not found, skipping dependency installation.
)

REM (optional) Show which Python is used and where we are
"%VENV_PYTHON%" -c "import sys, pathlib; print('[INFO] Using python:', sys.executable); print('[INFO] CWD:', pathlib.Path().resolve())"

REM 5. Launch the main launcher script (forwarding any arguments)
echo [INFO] Launching application via launcher.py ...
"%VENV_PYTHON%" launcher.py %*
if errorlevel 1 (
    echo [ERROR] launcher.py exited with an error.
    echo [HINT] Review the traceback above to see which module or setting failed.
    goto :end
)

goto :eof

:end
echo.
echo Press any key to exit...
pause >nul
endlocal
