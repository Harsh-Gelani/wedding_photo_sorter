@echo off
setlocal
cd /d "%~dp0"

set "FOLDER=%~1"
if "%FOLDER%"=="" set /p "FOLDER=Enter photo folder path: "
set "FOLDER=%FOLDER:"=%"
if "%FOLDER:~-1%"=="\" set "FOLDER=%FOLDER:~0,-1%"

if "%FOLDER%"=="" (
  echo No folder path entered.
  pause
  exit /b 1
)
if not exist "%FOLDER%" (
  echo Folder not found: "%FOLDER%"
  pause
  exit /b 1
)

for %%I in ("%FOLDER%") do set "FUNC_NAME=%%~nxI"
if "%FUNC_NAME%"=="" set "FUNC_NAME=Wedding Function"

".venv\Scripts\python.exe" "scripts\publish_function.py" --name "%FUNC_NAME%" --photos-dir "%FOLDER%" --recursive --site-url "https://weddingphotosorter.vercel.app"
echo.
pause
