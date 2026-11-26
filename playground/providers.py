"""모델 회사별 설정, API 키 저장, 모델 생성."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv, set_key, unset_key
from langchain.chat_models import init_chat_model

APP_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = APP_DIR / ".env"

# 모델 이름은 바뀔 수 있으므로 화면에서 "직접 입력"도 할 수 있게 했습니다.
PROVIDERS: dict[str, dict] = {
    "OpenAI": {
        "env": "OPENAI_API_KEY",
        "prefix": "openai",
        # 2026-11 기준. gpt-5, gpt-5-mini는 2026-12-11 종료 예정
        "models": ["gpt-6.2-sol", "gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-astra"],
        "embedding": "openai:text-embedding-3-small",
        "key_url": "https://platform.openai.com/api-keys",
        "key_hint": "sk- 로 시작합니다",
    },
    "Claude (Anthropic)": {
        "env": "ANTHROPIC_API_KEY",
        "prefix": "anthropic",
        # 2026-11 기준
        "models": ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"],
        "embedding": None,  # Anthropic은 임베딩 모델이 없어 RAG 탭은 키워드 검색을 씁니다.
        "key_url": "https://console.anthropic.com/settings/keys",
        "key_hint": "sk-ant- 로 시작합니다",
    },
    "Gemini (Google)": {
        "env": "GOOGLE_API_KEY",
        "prefix": "google_genai",
        # 2026-11 기준. gemini-2.5-flash/pro는 지원 종료 예정, gemini-3-pro-preview는 종료됨
        # 첫 번째가 기본값. flash-lite는 무료 등급에서도 빠르고 덜 붐빕니다.
        "models": ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-argon"],
        "embedding": "google_genai:gemini-embedding-001",  # 텍스트 전용, 현행 유지
        "key_url": "https://aistudio.google.com/apikey",
        "key_hint": "AIza 로 시작합니다",
    },
}


def load_keys() -> None:
    """앱 폴더의 .env 파일에 저장된 키를 환경 변수로 불러옵니다."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)


def get_key(provider: str) -> str:
    return os.environ.get(PROVIDERS[provider]["env"], "").strip()


def save_key(provider: str, key: str) -> None:
    key = key.strip()
    env = PROVIDERS[provider]["env"]
    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), env, key, quote_mode="never")
    os.environ[env] = key


def delete_key(provider: str) -> None:
    env = PROVIDERS[provider]["env"]
    if ENV_PATH.exists():
        unset_key(str(ENV_PATH), env)
    os.environ.pop(env, None)


def mask(key: str) -> str:
    if len(key) <= 10:
        return "****"
    return f"{key[:6]}…{key[-4:]}"


def get_llm(provider: str, model: str, fast: bool = True):
    """'openai:gpt-6.2-sol'처럼 문자열 하나로 모델을 만듭니다.

    fast=True면 생각(추론) 단계를 낮게 잡아 답이 빨리 나옵니다. 세 회사 모두 reasoning_effort로 지정합니다.
    재시도는 2번, 응답 대기는 최대 90초로 줄였습니다. (라이브러리 기본값은 최대 10분 대기)
    """
    kwargs = {"max_retries": 2, "timeout": 90}
    if fast:
        kwargs["reasoning_effort"] = "low"
    return init_chat_model(f"{PROVIDERS[provider]['prefix']}:{model}", **kwargs)


def check_connection(provider: str, model: str) -> tuple[bool, str]:
    """답변을 생성하지 않고 '모델 정보 조회'만 해서 키와 모델 이름을 확인합니다. 비용이 들지 않고 빠릅니다."""
    import json
    import time
    import urllib.error
    import urllib.parse
    import urllib.request

    key = get_key(provider)
    name = urllib.parse.quote(model, safe="")
    if provider == "OpenAI":
        url, headers = f"https://api.openai.com/v1/models/{name}", {"Authorization": f"Bearer {key}"}
    elif provider.startswith("Claude"):
        url, headers = f"https://api.anthropic.com/v1/models/{name}", {"x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        url, headers = f"https://generativelanguage.googleapis.com/v1beta/models/{name}", {"x-goog-api-key": key}

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10):
            pass
        return True, f"연결 성공: 키와 모델 이름 모두 정상입니다. ({time.perf_counter() - start:.1f}초)"
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        if exc.code in (401, 403) or (exc.code == 400 and "API_KEY" in body.upper()):
            return False, "API 키가 올바르지 않습니다. 키를 다시 복사해서 넣어 주세요."
        if exc.code == 404 or (exc.code == 400 and "model name" in body.lower()):
            return False, f"키는 정상인데 모델 '{model}'을 찾을 수 없습니다. 다른 모델을 고르거나 직접 입력해 주세요."
        if exc.code == 429:
            return False, "요청 한도를 넘었습니다. 잠시 후 다시 시도하거나 결제 정보를 확인해 주세요."
        try:
            detail = json.loads(body).get("error", {}).get("message", "")
        except Exception:
            detail = body[:200]
        return False, f"연결 실패 (HTTP {exc.code}): {detail}"
    except Exception as exc:
        return False, f"서버에 연결하지 못했습니다. 인터넷 연결을 확인해 주세요. ({exc})"


def get_embeddings(provider: str):
    """임베딩 모델을 돌려줍니다. 없는 회사(Claude)는 None."""
    name = PROVIDERS[provider]["embedding"]
    if not name:
        return None
    from langchain.embeddings import init_embeddings

    return init_embeddings(name)


def text_of(message) -> str:
    """모델 응답에서 글자만 꺼냅니다. (회사마다 content 형식이 달라서 통일)"""
    text = getattr(message, "text", None)
    if isinstance(text, str):  # langchain-core 1.x: .text 는 속성(문자열)
        if text:
            return str(text)
    elif callable(text):  # 예전 버전: .text() 메서드
        text = text()
        if isinstance(text, str) and text:
            return text
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def friendly_error(exc: Exception) -> str:
    """자주 나오는 오류를 알아듣기 쉬운 말로 바꿉니다."""
    msg = str(exc)
    low = msg.lower()
    if any(s in low for s in ["503", "unavailable", "high demand", "overloaded", "529"]):
        return (
            "모델 서버가 지금 붐빕니다(503). 무료 등급에서 자주 생기며 보통 잠깐 뒤에 풀립니다. "
            "잠시 후 다시 시도하거나 사이드바에서 다른 모델을 골라 보세요."
        )
    if ("reasoning" in low or "thinking" in low or "effort" in low) and any(
        s in low for s in ["not supported", "unsupported", "unknown parameter", "invalid"]
    ):
        return "이 모델은 '빠른 응답 모드'를 지원하지 않습니다. 왼쪽 사이드바에서 빠른 응답 모드를 끄고 다시 시도해 주세요."
    if any(s in low for s in ["401", "invalid api key", "invalid x-api-key", "api key not valid", "incorrect api key", "authentication"]):
        return "API 키가 올바르지 않습니다. 왼쪽에서 키를 다시 확인해 주세요."
    if any(s in low for s in ["404", "not found", "does not exist", "model_not_found"]):
        return "모델 이름을 찾을 수 없습니다. 왼쪽에서 다른 모델을 고르거나 직접 입력해 보세요."
    if any(s in low for s in ["429", "quota", "rate limit", "insufficient", "credit"]):
        return "사용 한도나 크레딧이 부족합니다. 잠시 후 다시 시도하거나 결제 정보를 확인해 주세요."
    if any(s in low for s in ["connection", "timed out", "timeout", "getaddrinfo"]):
        return "인터넷 연결을 확인해 주세요."
    return f"오류가 났습니다: {msg[:400]}"
