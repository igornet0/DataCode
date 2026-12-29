@echo off
setlocal EnableExtensions

set "SRC=%~dp0bin"
if not exist "%SRC%" (
  echo error: bin folder not found next to install.bat
  exit /b 1
)

if defined INSTALL_DIR (
  set "DEST=%INSTALL_DIR%"
) else (
  set "DEST=%LOCALAPPDATA%\DataCode\bin"
)

if not exist "%DEST%" mkdir "%DEST%"

copy /Y "%SRC%\datacode.exe" "%DEST%\" >nul
copy /Y "%SRC%\dpm.exe" "%DEST%\" >nul
copy /Y "%SRC%\datacode-server.exe" "%DEST%\" >nul

echo Installed to %DEST%
echo Add this folder to your PATH, then run: datacode --help
endlocal