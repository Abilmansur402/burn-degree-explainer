@echo off
rem Starts the burn degree app on this computer only and opens it in the browser (http://127.0.0.1:7860).
cd /d "%~dp0"
set GRADIO_ANALYTICS_ENABLED=False
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" app.py
pause
