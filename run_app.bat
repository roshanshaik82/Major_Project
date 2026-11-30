@echo off
REM Starts the web interface. Double-click or run: run_app.bat
REM Then open http://127.0.0.1:8501 in a browser. Press Ctrl+C to stop.
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (echo Run setup_windows.bat first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
streamlit run app\streamlit_app.py
