\
@echo off
setlocal
cd /d "%~dp0"

echo === MotivaSCI Windows build ===
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher not found. Install 64-bit Python 3.10 first.
  pause
  exit /b 1
)

if not exist "car-ani-right.mp4" (
  echo Missing required video: car-ani-right.mp4
  goto :missing
)
if not exist "Car-Plantar-Flexion.mp4" (
  echo Missing required video: Car-Plantar-Flexion.mp4
  goto :missing
)
if not exist "plantar_flexion.mp4" (
  echo Missing required video: plantar_flexion.mp4
  goto :missing
)

if not exist ".venv" py -3.10 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
if errorlevel 1 goto :failed

pyinstaller --noconfirm --clean MotivaSCI.spec
if errorlevel 1 goto :failed

echo.
echo BUILD COMPLETE.
echo Portable application folder: dist\MotivaSCI\
echo Copy the entire folder to another Windows PC to use the portable version.
echo For an installer, open installer\MotivaSCI.iss in Inno Setup and compile it.
pause
exit /b 0

:missing
echo.
echo Copy all three experiment MP4 files into this folder, then run this script again.
pause
exit /b 1

:failed
echo.
echo Build failed. Review the error above.
pause
exit /b 1
