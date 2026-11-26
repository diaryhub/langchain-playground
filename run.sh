#!/usr/bin/env bash
# macOS / Linux 실행 스크립트: 터미널에서 ./run.sh
cd "$(dirname "$0")"
if [ ! -x .venv/bin/streamlit ]; then
  echo "먼저 ./install.sh 를 실행해 주세요."
  exit 1
fi
( sleep 5; (open http://localhost:8501 || xdg-open http://localhost:8501) >/dev/null 2>&1 ) &
.venv/bin/streamlit run app.py
