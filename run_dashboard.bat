@echo off
setlocal
cd /d "%~dp0"

REM Create a virtual environment if it doesn't exist
if not exist .venv (
  py -m venv .venv
)

REM Activate venv
call .venv\Scripts\activate.bat

REM Ensure dependencies are installed
python -m pip install --upgrade pip
pip install flask opencv-python requests ultralytics

REM Start Flask app in a new window
start "AgriGuard Server" cmd /c python app.py

REM Wait a moment for the server to start
ping 127.0.0.1 -n 3 >nul

REM Open dashboard in default browser
start http://127.0.0.1:5000/

endlocal
