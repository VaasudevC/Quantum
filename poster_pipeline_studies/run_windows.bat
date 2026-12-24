@echo off
rem One command on Windows:  run_windows.bat          (full run)      run_windows.bat quick   (smoke test only)
cd /d %~dp0
if not exist .venv ( python -m venv .venv && .venv\Scripts\pip install -q -r requirements.txt )
.venv\Scripts\python -m tests.test_matches_campaign || exit /b 1
.venv\Scripts\python -m qecg.run --quick --workers 3
if "%1"=="quick" exit /b 0
.venv\Scripts\python -m qecg.run --workers 3
