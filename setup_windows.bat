@echo off
REM One-time setup on Windows. Needs Python 3.11 from python.org. Double-click or run: setup_windows.bat
cd /d "%~dp0"
py -3.11 -m venv .venv || goto :error
call .venv\Scripts\activate.bat || goto :error
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :error
echo.
echo Setup finished. Start the app with run_app.bat
pause
exit /b 0

:error
echo.
echo Setup failed. Install Python 3.11 from python.org first.
pause
exit /b 1
