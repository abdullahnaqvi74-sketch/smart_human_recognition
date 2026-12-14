@echo off
rem Start the Smart Human Recognition dashboard for this laptop and the local network (Wi-Fi/LAN).
rem Double-click this file, or run it from a terminal. Close the window (or press Ctrl+C) to stop.
rem Other devices on the same network open: http://<this-laptop's-IP>:8501
rem Do NOT forward port 8501 on your router: the dashboard holds biometric data and is meant for the local network only.

cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
    echo [!] The virtual environment is missing. See CLAUDE.md "Environment and commands" to create it.
    pause
    exit /b 1
)

echo.
echo  Smart Human Recognition - dashboard
echo  This laptop:      http://localhost:8501
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /c:"IPv4 Address"') do for /f "tokens=*" %%b in ("%%a") do echo  Same network:     http://%%b:8501
echo.
echo  Keep this window open while people use the dashboard.
echo.

".venv\Scripts\streamlit.exe" run app\main.py --server.headless true --browser.gatherUsageStats false
pause
