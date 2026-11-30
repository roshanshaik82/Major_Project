@echo off
REM One-time setup on Windows. Run from "Anaconda Prompt" inside the asd-eeg folder:
REM     setup_windows.bat
cd /d "%~dp0"
call conda create -n asd-eeg python=3.11 -y || goto :error
call conda activate asd-eeg || goto :error
pip install -r requirements.txt || goto :error
echo.
echo Setup finished. Start the app with run_app.bat
pause
exit /b 0

:error
echo.
echo Setup failed. Make sure Miniconda is installed and you are in "Anaconda Prompt".
pause
exit /b 1
