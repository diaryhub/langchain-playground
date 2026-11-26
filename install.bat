@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ============================================
echo   LangChain / LangGraph 체험 앱 설치
echo ============================================
echo.

where uv >nul 2>nul
if errorlevel 1 (
  echo [1/3] 파이썬 설치 도구 uv 를 설치합니다...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo uv 설치에 실패했습니다. 인터넷 연결을 확인하고 다시 실행해 주세요.
  pause
  exit /b 1
)

echo [2/3] Python 3.12 환경을 만듭니다. 처음에는 몇 분 걸릴 수 있습니다...
uv venv --python 3.12 --allow-existing .venv
if errorlevel 1 (
  echo 환경 만들기에 실패했습니다. 화면의 오류를 캡처해서 담당자에게 보내 주세요.
  pause
  exit /b 1
)

echo [3/3] 필요한 패키지를 설치합니다...
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 (
  echo 패키지 설치에 실패했습니다. 화면의 오류를 캡처해서 담당자에게 보내 주세요.
  pause
  exit /b 1
)

echo.
echo 설치가 끝났습니다. 이제 run.bat 을 더블클릭하세요.
pause
