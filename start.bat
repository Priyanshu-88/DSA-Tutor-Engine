@echo off
title DSA-LLM ENGINE
echo ========================================
echo   DSA-LLM ENGINE - Starting Server...
echo ========================================
echo.

cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

".\venv\Scripts\python.exe" run_server.py

echo.
echo Server stopped.
pause
