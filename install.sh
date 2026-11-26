#!/usr/bin/env bash
# macOS / Linux 설치 스크립트: 터미널에서 ./install.sh
set -e
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/3] 파이썬 설치 도구 uv 를 설치합니다..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
echo "[2/3] Python 3.12 환경을 만듭니다..."
uv venv --python 3.12 --allow-existing .venv
echo "[3/3] 필요한 패키지를 설치합니다..."
uv pip install --python .venv/bin/python -r requirements.txt
echo "설치가 끝났습니다. ./run.sh 로 실행하세요."
