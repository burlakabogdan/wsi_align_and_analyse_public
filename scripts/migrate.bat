@echo off
REM Alembic migration helper for Windows

REM Locate repo root (directory of this script)
set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%.."

REM Activate venv if exists
if exist .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
)

if "%1"=="" (
    echo Usage: migrate.bat [upgrade|revision] [additional alembic args]
    echo.
    echo Examples:
    echo   migrate.bat revision -m "add new table"
    echo   migrate.bat upgrade head
    goto :eof
)

set ACTION=%1
shift

if "%ACTION%"=="revision" (
    alembic revision --autogenerate %*
) else if "%ACTION%"=="upgrade" (
    alembic upgrade %*
) else if "%ACTION%"=="downgrade" (
    alembic downgrade %*
) else (
    echo Unknown action: %ACTION%
    exit /b 1
)
