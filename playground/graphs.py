"""LangGraph 탭에서 쓰는 그래프 두 개: 조건부 분기, Send 병렬 실행."""

from __future__ import annotations

import operator
import time
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from .providers import text_of

# ---------------------------------------------------------------- 1. 조건부 분기

ROUTE_LABELS = {"code": "코드 질문", "doc": "회사 문서 질문", "chat": "일상 대화"}

ROUTE_PROMPTS = {
    "code": "너는 친절한 시니어 개발자야. 신입이 이해하기 쉽게 짧은 코드 예시와 함께 답해.",
    "doc": "너는 사내 규정 안내 담당자야. 실제 규정을 모르면 지어내지 말고, 어디에 확인하면 되는지 안내해.",
    "chat": "너는 다정한 동료야. 두세 문장으로 가볍게 답해.",
}


class RouteState(TypedDict, total=False):
    question: str
    category: str
    reason: str
    answer: str


class Classification(BaseModel):
    category: Literal["code", "doc", "chat"] = Field(
        description="code: 프로그래밍이나 코드 질문, doc: 회사 규정·절차·문서 질문, chat: 그 외 잡담"
    )
    reason: str = Field(description="그렇게 분류한 이유 한 문장")


def build_router_graph(llm):
    classifier = llm.with_structured_output(Classification)

    def classify(state: RouteState):
        result = classifier.invoke(
            [("system", "사용자 질문을 code, doc, chat 중 하나로 분류해."), ("human", state["question"])]
        )
        return {"category": result.category, "reason": result.reason}

    def make_answer(kind: str):
        def answer(state: RouteState):
            reply = llm.invoke([("system", ROUTE_PROMPTS[kind]), ("human", state["question"])])
            return {"answer": text_of(reply)}

        return answer

    g = StateGraph(RouteState)
    g.add_node("classify", classify)
    for kind in ROUTE_PROMPTS:
        g.add_node(kind, make_answer(kind))
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", lambda s: s["category"], list(ROUTE_PROMPTS))
    for kind in ROUTE_PROMPTS:
        g.add_edge(kind, END)
    return g.compile()


# ---------------------------------------------------------------- 2. Send 병렬 실행

SOURCES = {
    "GitHub": "코드 저장소",
    "Notion": "사내 위키",
    "Slack": "팀 대화",
}

# 체험용 가짜 검색 결과. 실제 서비스라면 각 시스템의 API를 부릅니다.
FAKE_RESULTS = {
    "GitHub": "auth/middleware.py 에 API 요청마다 Bearer 토큰을 검사하는 코드가 있음. 토큰 만료는 1시간.",
    "Notion": "'API 인증 가이드' 문서: 발급은 개발자 포털에서, 키는 .env 에 보관하고 저장소에 올리지 말 것.",
    "Slack": "#backend 채널: 지난주 토큰 갱신 로직을 refresh 토큰 방식으로 바꿨다는 공지가 있음.",
}


class ParallelState(TypedDict, total=False):
    query: str
    sources: list[str]
    results: Annotated[list[str], operator.add]  # 리듀서: 동시에 와도 이어 붙임
    answer: str


class SearchInput(TypedDict):
    query: str
    source: str


def build_parallel_graph(llm, delay: float = 1.0):
    def fan_out(state: ParallelState):
        return [Send("search", {"query": state["query"], "source": s}) for s in state["sources"]]

    def search(item: SearchInput):
        time.sleep(delay)  # 각 검색이 1초 걸린다고 가정
        return {"results": [f"[{item['source']}] {FAKE_RESULTS[item['source']]}"]}

    def merge(state: ParallelState):
        joined = "\n".join(state.get("results", []))
        reply = llm.invoke(
            [
                ("system", "아래 검색 결과만 근거로 질문에 세 문장 이내로 답해. 출처 이름을 괄호로 붙여."),
                ("human", f"질문: {state['query']}\n\n검색 결과:\n{joined}"),
            ]
        )
        return {"answer": text_of(reply)}

    g = StateGraph(ParallelState)
    g.add_node("search", search)
    g.add_node("merge", merge)
    g.add_conditional_edges(START, fan_out, ["search"])
    g.add_edge("search", "merge")
    g.add_edge("merge", END)
    return g.compile()


# ---------------------------------------------------------------- 그래프 그림 (Graphviz DOT)


def to_dot(compiled, visited: set[str] | None = None, labels: dict[str, str] | None = None) -> str:
    """컴파일된 그래프를 Graphviz 그림으로 바꿉니다. 지나간 노드는 파랗게 칠합니다."""
    visited = visited or set()
    labels = labels or {}
    graph = compiled.get_graph()
    lines = [
        "digraph G {",
        'rankdir=TB; bgcolor="transparent";',
        'node [shape=box, style="rounded,filled", fontname="Malgun Gothic", fontsize=12, color="#9AA0A6", fillcolor="#F1F3F4"];',
        'edge [color="#9AA0A6", fontname="Malgun Gothic", fontsize=10];',
    ]
    for node_id in graph.nodes:
        label = labels.get(node_id, node_id)
        if node_id in ("__start__", "__end__"):
            label = "START" if node_id == "__start__" else "END"
            lines.append(f'"{node_id}" [label="{label}", shape=ellipse, fillcolor="#FFFFFF"];')
        elif node_id in visited:
            lines.append(f'"{node_id}" [label="{label}", fillcolor="#1F5FBF", fontcolor="#FFFFFF", color="#1F5FBF"];')
        else:
            lines.append(f'"{node_id}" [label="{label}"];')
    for edge in graph.edges:
        style = "dashed" if edge.conditional else "solid"
        on_path = (edge.source in visited or edge.source == "__start__") and (
            edge.target in visited or edge.target == "__end__"
        )
        color = '"#1F5FBF", penwidth=2' if (visited and on_path) else '"#9AA0A6"'
        lines.append(f'"{edge.source}" -> "{edge.target}" [style={style}, color={color}];')
    lines.append("}")
    return "\n".join(lines)
