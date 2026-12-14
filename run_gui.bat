@echo off
title LOL-v2 Low-Light Enhancer
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 goto nopython

echo ============================================================
echo   LOL-v2 Low-Light Enhancer - giao dien keo tha anh
echo   Trinh duyet se tu mo. Nhan Ctrl+C tai day de tat.
echo ============================================================
echo.
python app.py %*
goto end

:nopython
echo.
echo [LOI] Khong tim thay Python trong PATH.
echo.
echo   1. Cai Python 3.10 tro len tu https://www.python.org/downloads/
echo   2. Khi cai nho tick "Add python.exe to PATH"
echo   3. Cai thu vien:  python -m pip install -r requirements.txt
echo.
pause

:end
