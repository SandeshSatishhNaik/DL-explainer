@echo off
title Deep Learning Atlas
cd /d "%~dp0"
where node >nul 2>nul
if errorlevel 1 (
  echo.
  echo   Node.js was not found on your PATH.
  echo   Install it from https://nodejs.org  ^(any LTS^), then run this again.
  echo.
  pause
  exit /b 1
)
node serve.mjs
pause
