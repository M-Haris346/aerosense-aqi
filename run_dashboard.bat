@echo off
REM AeroSense AI - one-click dashboard launcher (Windows).
REM Creates a local venv on first run, installs requirements, starts Streamlit.

cd /d "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo Creating virtual environment with Python 3.12...
    py -3.12 -m venv venv || (
        echo [ERROR] Python 3.12 not found. Install it, or edit this file to use your Python.
        pause
        exit /b 1
    )
    call "venv\Scripts\activate.bat"
    python -m pip install -r requirements.txt
) else (
    call "venv\Scripts\activate.bat"
)

echo Opening http://localhost:8501 ...  (CTRL+C to stop)
streamlit run app.py
pause
