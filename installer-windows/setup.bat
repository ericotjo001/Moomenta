@echo off
rem Windows: double-click to run setup.
setlocal
cd /d "%~dp0.."
set "ARCH=x86_64"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "ARCH=aarch64"
if /i "%PROCESSOR_ARCHITEW6432%"=="ARM64" set "ARCH=aarch64"
set "SETUP=%CD%\bin\windows-%ARCH%\setup.exe"
rem ARM64 PCs can run the x64 build
if not exist "%SETUP%" set "SETUP=%CD%\bin\windows-x86_64\setup.exe"
if exist "%SETUP%" goto run
echo This download has no Windows build (bin\windows-%ARCH%\setup.exe is missing).
pause
exit /b 1
:run
"%SETUP%" %*
rem success: the window closes by itself
if errorlevel 1 (echo. & pause)
