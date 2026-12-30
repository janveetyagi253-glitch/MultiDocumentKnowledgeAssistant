@echo off
cd /d "%~dp0"
if not exist venv (
  echo Creating Python virtual environment...
  python -m venv venv
)
call venv\Scripts\activate
echo Installing project dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist .env copy .env.example .env
echo.
echo Starting Multi Document Knowledge Assistant...
echo Open http://127.0.0.1:5000 in your browser.
python app.py
pause
