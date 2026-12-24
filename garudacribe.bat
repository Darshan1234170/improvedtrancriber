@echo off
setlocal EnableExtensions
title Garuda AI Transcriber

cd /d "%~dp0"

set "PORT=8768"
set "URL=http://127.0.0.1:%PORT%/"

netstat -ano -p tcp | findstr /R /C:":%PORT% .*LISTENING" >nul 2>nul
if not errorlevel 1 (
  echo Garuda AI Transcriber is already running on %URL%
  call :openbrowser
  exit /b 0
)

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Python environment not found:
  echo   %PY%
  echo Create the venv and install requirements-windows.txt first.
  pause
  exit /b 1
)

rem Keep BLAS/OpenMP thread pools small so numpy/scipy do not commit hundreds of MB.
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"
set "VECLIB_MAXIMUM_THREADS=1"

echo ==================================================
echo  Garuda AI - Emergency Call Transcriber
echo  Local URL: %URL%
echo  Close this window or press Ctrl+C to stop.
echo ==================================================
echo.
call :openbrowser
"%PY%" -u worker_windows.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo [ERROR] Transcriber exited with code %RC%.
  pause
)
exit /b %RC%

:openbrowser
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 120;$i++){try{$c=New-Object Net.Sockets.TcpClient;$c.Connect('127.0.0.1',%PORT%);$c.Close();Start-Process 'http://127.0.0.1:%PORT%/';exit}catch{Start-Sleep -Milliseconds 500}}"
exit /b 0
