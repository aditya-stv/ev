@echo off
title AMTEAD EVCI Security Console
echo ======================================================================
echo   AMTEAD EVCI Security Console
echo   Live Deep SVDD + Contractive AE inference on the CICEV2023 test split
echo ======================================================================
echo.
cd /d "%~dp0"
if not exist "data\cicev_test_package.pkl" (
  echo Test package missing - building it from the CICEV2023 dataset ...
  python build_real_dataset.py || goto :error
)
echo Open http://localhost:8000 in a browser. Press Ctrl+C to stop.
echo.
python server.py
pause
exit /b 0

:error
echo Failed to build the test package.
pause
exit /b 1
