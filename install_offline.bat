@echo off
setlocal EnableDelayedExpansion

cd /d "%~dp0"

echo ============================================
echo  Offline Dependency Installer
echo ============================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    pause
    exit /b 1
)

for /f "delims=" %%A in ('python -c "import sys; print('x64' if sys.maxsize > 2**32 else 'x86')"') do set "ARCH=%%A"
for /f "delims=" %%V in ('python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"') do set "PYVER=%%V"

echo Detected Python %PYVER% ^(%ARCH%^)

set "WHEEL_DIR=%~dp0wheels\%ARCH%"
set "FALLBACK_DIR=%~dp0wheels\x86"
set "LIBS_DIR=%~dp0libs"
set "REQ_FILE=%~dp0requirements.txt"

if not exist "%REQ_FILE%" (
    echo [ERROR] requirements.txt not found in %~dp0
    pause
    exit /b 1
)

set "FIND_LINKS="
if exist "%WHEEL_DIR%" (
    set "FIND_LINKS=--find-links="%WHEEL_DIR%""
)

if /i "%ARCH%"=="x64" (
    if exist "%FALLBACK_DIR%" (
        set "FIND_LINKS=!FIND_LINKS! --find-links="%FALLBACK_DIR%""
    )
)

if not defined FIND_LINKS (
    echo [ERROR] No valid wheel directories found in %~dp0wheels\
    echo Please place offline .whl files inside wheels\%ARCH% ^(or wheels\x86^).
    pause
    exit /b 1
)

if not exist "%LIBS_DIR%" (
    mkdir "%LIBS_DIR%"
)

echo Installing dependencies offline into "%LIBS_DIR%"...
echo Search paths: %FIND_LINKS%
python -m pip install --no-index %FIND_LINKS% --target="%LIBS_DIR%" --upgrade -r "%REQ_FILE%"

if errorlevel 1 (
    echo [ERROR] Offline installation failed. Verify wheel files match Python %PYVER% ^(%ARCH%^).
    pause
    exit /b 1
)

echo [SUCCESS] Offline dependencies installed into "%LIBS_DIR%".
pause
exit /b 0
