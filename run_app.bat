@echo off
REM Starts the web interface. Run from "Anaconda Prompt" inside the asd-eeg folder:
REM     run_app.bat
REM then open http://127.0.0.1:8501 in a browser. Press Ctrl+C to stop.
cd /d "%~dp0"
call conda activate asd-eeg || (echo Run setup_windows.bat first. & pause & exit /b 1)
streamlit run app\streamlit_app.py
