@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
  echo 아직 설치되지 않았습니다. 먼저 install.bat 을 더블클릭해 주세요.
  pause
  exit /b 1
)
echo 체험 앱을 켭니다. 잠시 후 브라우저가 열립니다.
echo 브라우저가 안 열리면 주소창에 http://localhost:8501 을 입력하세요.
echo 끝낼 때는 이 창을 닫으면 됩니다.
echo.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 5; Start-Process 'http://localhost:8501'"
".venv\Scripts\streamlit.exe" run app.py
pause
