@echo off
chcp 65001 >nul
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\start.ps1"
if errorlevel 1 (
    echo.
    echo [ERROR] Launch failed. See message above.
    pause
    exit /b 1
)
