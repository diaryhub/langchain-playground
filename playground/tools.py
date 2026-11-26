"""체험용 도구 모음. 도구 에이전트 탭과 사람 승인 탭에서 씁니다."""

from __future__ import annotations

import ast
import json
import operator
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from langchain.tools import tool

KST = timezone(timedelta(hours=9))


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "langchain-playground"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.load(resp)


@tool
def get_weather(city: str) -> str:
    """도시의 현재 기온과 풍속을 조회합니다. city는 '서울', 'Busan', 'Tokyo'처럼 도시 이름 하나입니다."""
    try:
        q = urllib.parse.urlencode({"name": city, "count": 1, "language": "ko"})
        geo = _get_json(f"https://geocoding-api.open-meteo.com/v1/search?{q}")
        if not geo.get("results"):
            return f"'{city}' 도시를 찾지 못했습니다. 영어 이름으로 다시 시도해 보세요."
        place = geo["results"][0]
        q2 = urllib.parse.urlencode(
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,wind_speed_10m",
            }
        )
        now = _get_json(f"https://api.open-meteo.com/v1/forecast?{q2}")["current"]
        return f"{place['name']}: 현재 기온 {now['temperature_2m']}°C, 풍속 {now['wind_speed_10m']} km/h"
    except Exception as exc:  # 도구 오류는 문자열로 돌려주면 모델이 보고 대응할 수 있습니다.
        return f"날씨 조회에 실패했습니다: {exc}"


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_eval(node.right)) > 100:
            raise ValueError("지수가 너무 큽니다")
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("숫자와 + - * / ** % ( ) 만 쓸 수 있습니다")


@tool
def calculator(expression: str) -> str:
    """사칙연산 계산기입니다. expression은 '(1200 * 3) / 4'처럼 숫자와 연산자로 된 식입니다."""
    try:
        result = _eval(ast.parse(expression, mode="eval").body)
        return f"{expression} = {result}"
    except Exception as exc:
        return f"계산할 수 없습니다: {exc}"


@tool
def get_current_time() -> str:
    """지금 한국 시간(KST) 날짜와 시각을 알려줍니다."""
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M (%A) KST")


AGENT_TOOLS = [get_weather, calculator, get_current_time]


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """메일을 보냅니다. to는 받는 사람, subject는 제목, body는 본문입니다."""
    # 체험용이라 실제로 보내지 않습니다.
    return f"(체험용, 실제 발송 안 됨) {to} 에게 '{subject}' 메일을 보냈습니다."
