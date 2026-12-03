"""LangChain · LangGraph 체험 앱 (인턴 교육용).

실행: run.bat 더블클릭 (또는 .venv\\Scripts\\streamlit run app.py)
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import streamlit as st
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from playground import providers as pv
from playground import rag, snippets
from playground.graphs import (
    ROUTE_LABELS,
    SOURCES,
    build_parallel_graph,
    build_router_graph,
    to_dot,
)
from playground.tools import AGENT_TOOLS, send_email

SAMPLE_DOC = Path(__file__).resolve().parent / "sample_docs" / "가상회사_사내_가이드.md"

st.set_page_config(page_title="LangChain · LangGraph 체험", page_icon="🦜", layout="wide")
ss = st.session_state


# ===================================================================== 사이드바: 모델과 API 키

with st.sidebar:
    st.header("모델 설정")
    provider = st.selectbox("모델 회사", list(pv.PROVIDERS), key="provider")
    info = pv.PROVIDERS[provider]
    key_widget = f"key_input_{info['prefix']}"

    def _save_key_from_input():
        value = ss.get(key_widget, "").strip()
        if value:
            pv.save_key(provider, value)
            ss[key_widget] = ""
            ss["key_saved_msg"] = provider

    saved_key = pv.get_key(provider)
    if saved_key:
        st.success(f"API 키 등록됨: {pv.mask(saved_key)}")
    else:
        st.warning("API 키가 아직 없습니다.")

    # type="password"로 두면 크롬이 회원가입 창으로 보고 비밀번호 생성·저장 창을 띄웁니다.
    # 그래서 일반 입력창으로 두고, 입력한 글자만 CSS로 가립니다.
    st.markdown(
        "<style>[class*='st-key-key_input_'] input {-webkit-text-security: disc;}</style>",
        unsafe_allow_html=True,
    )
    st.text_input(
        "API 키 (붙여넣고 Enter)",
        autocomplete="off",
        key=key_widget,
        on_change=_save_key_from_input,
        placeholder=info["key_hint"],
    )
    st.caption(f"[키 발급 페이지 열기]({info['key_url']})  \n키는 지금 이 브라우저 창에만 보관되고 서버나 파일에 저장되지 않습니다. 새로고침하면 다시 입력해 주세요.")
    if ss.pop("key_saved_msg", None) == provider:
        st.toast("API 키를 등록했습니다. 창을 닫거나 새로고침하면 다시 입력해야 합니다.")

    choice = st.selectbox("모델", info["models"] + ["직접 입력"], key=f"model_{provider}")
    if choice == "직접 입력":
        model = st.text_input("모델 이름", key=f"custom_model_{provider}", placeholder="예: gpt-6.2-sol").strip()
    else:
        model = choice

    fast_mode = st.toggle(
        "빠른 응답 모드",
        value=True,
        key="fast_mode",
        help="최신 모델은 답하기 전에 '생각'하는 단계가 있어 느릴 수 있습니다. 켜 두면 생각을 짧게 해서 빨리 답합니다. (reasoning_effort='low')",
    )

    col_test, col_del = st.columns(2)
    test_clicked = col_test.button("연결 테스트", disabled=not saved_key or not model)
    if col_del.button("키 삭제", disabled=not saved_key):
        pv.delete_key(provider)
        st.rerun()
    if test_clicked:
        with st.spinner("키와 모델 이름을 확인하는 중..."):
            ok, message = pv.check_connection(provider, model)
        (st.success if ok else st.error)(message)

    st.divider()
    st.caption(f"지금 쓰는 모델: `{info['prefix']}:{model or '?'}`")
    st.caption("LangChain에서는 이 문자열 하나만 바꾸면 회사를 바꿀 수 있습니다.")


def current_llm():
    """선택된 모델을 만듭니다. 키나 모델이 없으면 안내만 하고 None."""
    if not pv.get_key(provider):
        st.info("왼쪽 사이드바에서 모델 회사를 고르고 API 키를 먼저 등록해 주세요.")
        return None
    if not model:
        st.info("왼쪽에서 모델 이름을 입력해 주세요.")
        return None
    try:
        return pv.get_llm(provider, model, fast=fast_mode)
    except Exception as exc:
        st.error(pv.friendly_error(exc))
        return None


def example_buttons(prefix: str, examples: list[str]) -> str | None:
    """예시 질문 버튼. 누른 질문을 돌려줍니다."""
    st.caption("예시 질문")
    cols = st.columns(len(examples))
    picked = None
    for i, (col, text) in enumerate(zip(cols, examples)):
        if col.button(text, key=f"{prefix}_ex_{i}"):
            picked = text
    return picked


def render_messages(messages) -> None:
    """LangChain 메시지 목록을 채팅 화면으로 그립니다. 도구 호출과 결과도 보여 줍니다."""
    for m in messages:
        if isinstance(m, HumanMessage):
            st.chat_message("user").markdown(pv.text_of(m))
        elif isinstance(m, AIMessage):
            with st.chat_message("assistant"):
                for tc in m.tool_calls or []:
                    st.markdown(f"🔧 **도구 호출** `{tc['name']}` {json.dumps(tc['args'], ensure_ascii=False)}")
                text = pv.text_of(m)
                if text:
                    st.markdown(text)
        elif isinstance(m, ToolMessage):
            st.chat_message("assistant", avatar="📦").markdown(f"**도구 결과** ({m.name}): {tool_result_text(m)}")


def tool_result_text(m: ToolMessage) -> str:
    """도구 결과 글자. 사람이 수정해서 실행한 경우 라이브러리의 영어 안내문은 줄여서 보여 줍니다."""
    text = pv.text_of(m)
    if "Tool response:\n" in text:
        text = text.split("Tool response:\n", 1)[1] + "  _(사람이 수정한 내용으로 실행됨)_"
    elif text.startswith("User rejected the tool call"):
        reason = text.split("with reason:", 1)[-1].strip() if "with reason:" in text else ""
        text = f"사람이 실행을 거절함. 사유: {reason}" if reason else "사람이 실행을 거절함"
    return text


st.title("LangChain · LangGraph 체험")
st.caption("교육에서 본 기능을 코드 없이 눌러 보는 앱입니다. 각 탭의 '핵심 코드'를 펼치면 실제로 어떤 코드가 도는지 볼 수 있습니다.")

tabs = st.tabs(["① 도구 에이전트", "② 메모리", "③ 문서 검색 (RAG)", "④ LangGraph", "⑤ 사람 승인 (HITL)"])


# ===================================================================== ① 도구 에이전트

with tabs[0]:
    st.subheader("도구를 쓰는 에이전트")
    st.write("질문하면 모델이 필요한 도구를 골라 부르고, 결과를 보고 답합니다. 쓸 수 있는 도구: **날씨 조회**, **계산기**, **현재 시각**")
    with st.expander("핵심 코드 보기"):
        st.code(snippets.AGENT, language="python")

    ss.setdefault("agent_history", [])
    picked = example_buttons(
        "agent",
        ["서울이랑 부산 중 지금 어디가 더 따뜻해?", "1,250,000원을 12개월로 나누면 한 달에 얼마야?", "지금 몇 시야? 퇴근까지 몇 시간 남았어? (퇴근 18시)"],
    )
    if st.button("대화 지우기", key="agent_clear"):
        ss.agent_history = []
        st.rerun()

    render_messages(ss.agent_history)
    question = st.chat_input("도구가 필요한 질문을 해 보세요", key="agent_input") or picked
    if question:
        llm = current_llm()
        if llm:
            st.chat_message("user").markdown(question)
            agent = create_agent(
                llm,
                AGENT_TOOLS,
                system_prompt="너는 도구를 쓰는 비서야. 필요하면 도구를 부르고, 결과를 바탕으로 한국어로 짧게 답해.",
            )
            messages = ss.agent_history + [HumanMessage(question)]
            calls = 0
            ok = False
            with st.status("에이전트가 일하는 중...", expanded=True) as status:
                try:
                    # stream_mode="updates": 모델 호출, 도구 실행을 단계마다 받아서 바로 보여 줍니다.
                    for chunk in agent.stream({"messages": messages}, stream_mode="updates"):
                        for node, update in chunk.items():
                            for m in (update or {}).get("messages", []) if isinstance(update, dict) else []:
                                messages.append(m)
                                if isinstance(m, AIMessage) and m.tool_calls:
                                    for tc in m.tool_calls:
                                        calls += 1
                                        st.markdown(f"🔧 `{tc['name']}` 호출: {json.dumps(tc['args'], ensure_ascii=False)}")
                                elif isinstance(m, ToolMessage):
                                    st.markdown(f"📦 결과: {tool_result_text(m)}")
                    status.update(label=f"완료 (도구 {calls}번 호출)", state="complete")
                    ok = True
                except Exception as exc:
                    status.update(label="실패", state="error")
                    st.error(pv.friendly_error(exc))
            if ok:
                ss.agent_history = messages
                time.sleep(0.8)  # 단계 표시를 잠깐 보여 준 뒤 대화 목록으로 정리
                st.rerun()


# ===================================================================== ② 메모리

with tabs[1]:
    st.subheader("메모리: thread_id로 대화 기억하기")
    st.write(
        "같은 **thread_id**(대화방 번호)로 말하면 앞의 대화를 기억하고, 번호를 바꾸면 처음부터 시작합니다. "
        "예: '제 이름은 김인턴이에요'라고 한 뒤 '제 이름이 뭐죠?'라고 물어보세요. 그다음 대화방을 바꿔서 같은 질문을 해 보세요."
    )
    with st.expander("핵심 코드 보기"):
        st.code(snippets.MEMORY, language="python")

    ss.setdefault("mem_saver", InMemorySaver())
    ss.setdefault("mem_threads", ["user-1"])
    col_a, col_b = st.columns([3, 1])
    thread_id = col_a.selectbox("대화방 (thread_id)", ss.mem_threads, index=len(ss.mem_threads) - 1, key="mem_thread")
    if col_b.button("새 대화방 만들기"):
        ss.mem_threads.append(f"user-{len(ss.mem_threads) + 1}")
        st.rerun()

    llm = current_llm()
    if llm:
        mem_agent = create_agent(
            llm,
            [],
            system_prompt="너는 친절한 동료야. 짧게 답해.",
            checkpointer=ss.mem_saver,
        )
        config = {"configurable": {"thread_id": thread_id}}
        history = mem_agent.get_state(config).values.get("messages", [])
        st.caption(f"`{thread_id}` 에 저장된 메시지: {len(history)}개")
        render_messages(history)
        text = st.chat_input(f"{thread_id} 에서 말하기", key="mem_input")
        if text:
            try:
                with st.spinner("답변 중..."):
                    mem_agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
                st.rerun()
            except Exception as exc:
                st.error(pv.friendly_error(exc))


# ===================================================================== ③ 문서 검색 (RAG)

with tabs[2]:
    st.subheader("문서 검색 (RAG)")
    st.write(
        "문서를 조각으로 나눠 저장해 두고, 질문과 관련된 조각을 찾아 답변 근거로 씁니다. "
        "검색 함수를 도구로 주기 때문에 에이전트가 필요할 때 스스로 검색합니다."
    )
    with st.expander("핵심 코드 보기"):
        st.code(snippets.RAG, language="python")
    with st.expander("실제 서비스와 다른 점 (체험용으로 단순화한 부분)"):
        st.markdown(
            "- **색인을 미리 만들어 둡니다.** 실무에서는 문서를 한 번 색인해 pgvector, Chroma, OpenSearch 같은 저장소에 넣어 두고, "
            "질문할 때는 검색만 합니다. 여기서는 '문서 등록하기'를 누를 때마다 메모리에 새로 만들고, 새로고침하면 사라집니다.\n"
            "- **문서가 훨씬 많습니다.** 샘플은 1,400자 정도라 검색이 거의 틀리지 않습니다. 실무에서는 비슷한 문서끼리 헷갈리거나, "
            "오래된 문서가 섞이거나, 부서별 열람 권한을 지켜야 하는 문제가 생깁니다.\n"
            "- **검색을 여러 단계로 다듬습니다.** 키워드 검색과 의미 검색을 섞는 하이브리드 검색, 결과를 다시 정렬하는 리랭커, "
            "부서·날짜 같은 메타데이터 필터, 질문 다시 쓰기를 흔히 붙입니다. 여기서는 한 가지 검색의 상위 k개를 그대로 씁니다.\n"
            "- **PDF를 더 꼼꼼히 읽습니다.** 여기서는 pypdf로 글자만 뽑아서 표나 스캔 문서는 깨지거나 비어 있을 수 있습니다.\n"
            "- **조각 크기도 다릅니다.** 샘플 문서가 짧아서 기본값을 300자, 겹침 50자로 줄였습니다. 슬라이드 예시는 1000자, 겹침 200자입니다."
        )

    col_src, col_opt = st.columns([1, 1])
    with col_src:
        source = st.radio("문서", ["샘플 문서 (가상회사 사내 가이드)", "내 파일 올리기"], key="rag_source")
        uploads = []
        if source == "내 파일 올리기":
            uploads = st.file_uploader("PDF, TXT, MD 파일", type=["pdf", "txt", "md"], accept_multiple_files=True)
    with col_opt:
        chunk_size = st.slider(
            "조각 크기 (글자 수)", 100, 1500, 300, 50, key="rag_size",
            help="샘플 문서가 1,400자 정도로 짧아 기본값을 300자로 줄였습니다. 슬라이드 예시는 1000자, 겹침 200자입니다.",
        )
        chunk_overlap = st.slider("겹치는 글자 수", 0, 300, 50, 10, key="rag_overlap")
        top_k = st.slider("한 번에 찾을 조각 수 (k)", 1, 5, 3, key="rag_k")

    if st.button("문서 등록하기", type="primary"):
        if source == "내 파일 올리기" and not uploads:
            st.warning("파일을 먼저 올려 주세요.")
        else:
            try:
                with st.spinner("문서를 읽고 나누는 중..."):
                    if source == "내 파일 올리기":
                        docs = [d for f in uploads for d in rag.load_file(f.name, f.getvalue())]
                        names = [f.name for f in uploads]
                    else:
                        docs = rag.load_file(SAMPLE_DOC.name, SAMPLE_DOC.read_bytes())
                        names = [SAMPLE_DOC.name]
                    chunks = rag.split(docs, chunk_size, chunk_overlap)
                    embeddings = pv.get_embeddings(provider) if pv.get_key(provider) else None
                    index = rag.build_index(chunks, embeddings)
                ss.rag = {"index": index, "chunks": chunks, "files": names, "provider": provider}
                ss.rag_log = []
            except Exception as exc:
                st.error(pv.friendly_error(exc))

    built = ss.get("rag")
    if built:
        st.success(
            f"등록됨: {', '.join(built['files'])} → 조각 {len(built['chunks'])}개, 검색 방식: {built['index'].kind} ({built['provider']})"
        )
        if built["index"].kind.startswith("키워드"):
            st.caption(
                "Claude는 임베딩 모델이 없어서 BM25 키워드 검색을 씁니다. 검색 엔진이 기본으로 쓰는 방식으로, "
                "실무에서는 이 키워드 검색을 의미 검색(임베딩)과 함께 쓰는 하이브리드 검색이 흔합니다. "
                "같은 뜻이라도 표현이 다르면 못 찾을 수 있으니, OpenAI나 Gemini 키로 등록해 의미 검색과 비교해 보세요."
            )
        with st.expander("나눠진 조각 미리 보기"):
            for c in built["chunks"][:30]:
                st.markdown(f"**조각 {c.metadata['chunk']}** ({c.metadata.get('source')}, {len(c.page_content)}자)")
                st.text(c.page_content[:400])

        ss.setdefault("rag_log", [])
        for item in ss.rag_log:
            st.chat_message("user").markdown(item["q"])
            with st.chat_message("assistant"):
                st.markdown(item["a"])
                with st.expander(f"찾아온 조각 {len(item['found'])}개 보기"):
                    for doc, score in item["found"]:
                        st.markdown(f"**조각 {doc.metadata.get('chunk')}** · 점수 {score:.3f}")
                        st.text(doc.page_content[:500])

        picked = example_buttons("rag", ["연차는 며칠이야?", "출장 경비는 어떻게 정산해?", "노트북을 잃어버리면 어떻게 해?"])
        rq = st.chat_input("문서에 대해 질문하기", key="rag_input") or picked
        if rq:
            llm = current_llm()
            if llm:
                found_log: list = []

                @tool
                def retrieve_context(query: str) -> str:
                    """등록된 사내 문서에서 질문과 관련된 내용을 검색합니다."""
                    hits = built["index"].search(query, top_k)
                    found_log.extend(hits)
                    return "\n\n".join(f"[조각 {d.metadata.get('chunk')}] {d.page_content}" for d, _ in hits)

                rag_agent = create_agent(
                    llm,
                    [retrieve_context],
                    system_prompt=(
                        "너는 사내 문서 안내 도우미야. 먼저 retrieve_context로 검색하고, 찾은 내용만 근거로 답해. "
                        "문서에 없으면 모른다고 말해. 답 끝에 참고한 조각 번호를 적어."
                    ),
                )
                try:
                    with st.spinner("검색하고 답변하는 중..."):
                        result = rag_agent.invoke({"messages": [{"role": "user", "content": rq}]})
                    ss.rag_log.append({"q": rq, "a": pv.text_of(result["messages"][-1]), "found": found_log})
                    st.rerun()
                except Exception as exc:
                    st.error(pv.friendly_error(exc))


# ===================================================================== ④ LangGraph

with tabs[3]:
    st.subheader("LangGraph: 흐름을 직접 그리기")
    mode = st.radio("예제", ["조건부 분기", "Send로 병렬 실행"], horizontal=True, key="lg_mode")

    if mode == "조건부 분기":
        st.write(
            "classify 노드가 질문을 **코드 / 회사 문서 / 일상 대화** 중 하나로 분류하고(구조화된 출력), "
            "분류 결과에 따라 다른 답변 노드로 갑니다. 지나간 경로가 파랗게 표시됩니다."
        )
        with st.expander("핵심 코드 보기"):
            st.code(snippets.BRANCH, language="python")
        labels = {
            "classify": "classify\\n질문 분류",
            "code": "code\\n코드 질문",
            "doc": "doc\\n회사 문서 질문",
            "chat": "chat\\n일상 대화",
        }
        picked = example_buttons("lg", ["파이썬 리스트 중복 제거 어떻게 해?", "연차 신청은 어디서 해?", "오늘 점심 뭐 먹지?"])
        lq = st.chat_input("질문을 넣어 어느 경로로 가는지 보세요", key="lg_input") or picked
        llm = current_llm()
        if llm:
            graph = build_router_graph(llm)
            if lq:
                visited: list[str] = []
                state: dict = {"question": lq}
                try:
                    with st.spinner("그래프 실행 중..."):
                        for chunk in graph.stream({"question": lq}, stream_mode="updates"):
                            for node, update in chunk.items():
                                visited.append(node)
                                state.update(update or {})
                    ss.lg_last = {"visited": visited, "state": state}
                except Exception as exc:
                    st.error(pv.friendly_error(exc))
            last = ss.get("lg_last")
            col_g, col_r = st.columns([1, 1])
            with col_g:
                st.graphviz_chart(to_dot(graph, set(last["visited"]) if last else set(), labels))
            with col_r:
                if last:
                    s = last["state"]
                    st.markdown(f"**질문:** {s.get('question')}")
                    st.markdown(f"**지나간 노드:** {' → '.join(['START'] + last['visited'] + ['END'])}")
                    st.markdown(f"**분류:** {ROUTE_LABELS.get(s.get('category'), s.get('category'))} · {s.get('reason', '')}")
                    st.markdown("**답변**")
                    st.write(s.get("answer", ""))
                    with st.expander("마지막 State 보기"):
                        st.json(s)
                else:
                    st.caption("질문을 넣으면 여기에 경로와 답변이 나옵니다.")

    else:
        st.write(
            "fan_out이 고른 소스마다 **Send**를 보내 search 노드를 동시에 실행합니다. 각 검색은 1초 걸리도록 만들었습니다. "
            "results에 붙인 **리듀서(operator.add)** 덕분에 동시에 돌아온 결과가 덮어써지지 않고 모두 모입니다."
        )
        st.caption("검색 결과는 체험용으로 미리 써 둔 가짜 데이터입니다.")
        with st.expander("핵심 코드 보기"):
            st.code(snippets.PARALLEL, language="python")
        chosen = st.multiselect("검색할 곳", list(SOURCES), default=list(SOURCES), key="par_sources")
        pq = st.text_input("질문", "API 요청은 어떻게 인증하나요?", key="par_q")
        llm = current_llm()
        if llm:
            pgraph = build_parallel_graph(llm)
            col_g, col_r = st.columns([1, 1])
            with col_g:
                st.graphviz_chart(to_dot(pgraph, {"search", "merge"} if ss.get("par_last") else set()))
            run = st.button("실행", type="primary", disabled=not chosen, key="par_run")
            if run:
                start = time.perf_counter()
                search_done = None
                results: list[str] = []
                answer = ""
                try:
                    with st.spinner("동시에 검색하는 중..."):
                        for chunk in pgraph.stream({"query": pq, "sources": chosen}, stream_mode="updates"):
                            for node, update in chunk.items():
                                if node == "search":
                                    results += (update or {}).get("results", [])
                                    search_done = time.perf_counter() - start
                                elif node == "merge":
                                    answer = (update or {}).get("answer", "")
                    ss.par_last = {"results": results, "answer": answer, "search_sec": search_done or 0.0, "n": len(chosen)}
                    st.rerun()
                except Exception as exc:
                    st.error(pv.friendly_error(exc))
            with col_r:
                last = ss.get("par_last")
                if last:
                    st.metric("검색 단계 걸린 시간", f"{last['search_sec']:.1f}초", f"하나씩 했다면 약 {last['n']}초", delta_color="off")
                    st.markdown("**모인 결과 (results)**")
                    for r in last["results"]:
                        st.markdown(f"- {r}")
                    st.markdown("**merge 노드의 답변**")
                    st.write(last["answer"])


# ===================================================================== ⑤ 사람 승인 (HITL)

with tabs[4]:
    st.subheader("사람 승인 (Human-in-the-loop)")
    st.write(
        "메일 보내기처럼 되돌리기 어려운 도구는 실행 직전에 멈추고 사람의 결정을 기다립니다. "
        "**승인**하면 그대로, **수정**하면 고친 내용으로 실행하고, **거절**하면 실행하지 않고 사유를 모델에게 전달합니다. "
        "(메일은 실제로 보내지 않습니다.)"
    )
    with st.expander("핵심 코드 보기"):
        st.code(snippets.HITL, language="python")

    ss.setdefault("hitl_saver", InMemorySaver())
    ss.setdefault("hitl_thread", str(uuid.uuid4()))
    ss.setdefault("hitl_pending", None)
    if st.button("새 대화 시작", key="hitl_reset"):
        ss.hitl_thread = str(uuid.uuid4())
        ss.hitl_pending = None
        st.rerun()

    llm = current_llm()
    if llm:
        hitl_agent = create_agent(
            llm,
            [send_email],
            system_prompt=(
                "너는 메일 비서야. 메일을 보내 달라는 요청이면 send_email 도구로 바로 보내. "
                "받는 사람이 이름뿐이면 이름을 그대로 to에 써. 결과는 한국어로 짧게 알려 줘."
            ),
            middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_email": True})],
            checkpointer=ss.hitl_saver,
        )
        hconfig = {"configurable": {"thread_id": ss.hitl_thread}}

        def handle(result):
            interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
            ss.hitl_pending = interrupts[0].value["action_requests"] if interrupts else None

        render_messages(hitl_agent.get_state(hconfig).values.get("messages", []))

        pending = ss.hitl_pending
        if pending:
            st.warning("⏸ 실행 직전에 멈췄습니다. 아래 내용을 확인하고 결정해 주세요.")
            decisions = []
            for i, req in enumerate(pending):
                with st.container(border=True):
                    st.markdown(f"**도구:** `{req['name']}`")
                    choice_i = st.radio("결정", ["승인", "수정해서 실행", "거절"], horizontal=True, key=f"hitl_choice_{i}")
                    args = dict(req["args"])
                    if choice_i == "수정해서 실행":
                        edited = {k: st.text_area(k, str(v), key=f"hitl_arg_{i}_{k}", height=80 if k == "body" else 68) for k, v in args.items()}
                        decisions.append({"type": "edit", "edited_action": {"name": req["name"], "args": edited}})
                    elif choice_i == "거절":
                        st.json(args)
                        reason = st.text_input("거절 사유", "받는 사람을 다시 확인해 주세요.", key=f"hitl_reason_{i}")
                        decisions.append({"type": "reject", "message": reason})
                    else:
                        st.json(args)
                        decisions.append({"type": "approve"})
            if st.button("결정 보내기", type="primary", key="hitl_send"):
                try:
                    with st.spinner("이어서 실행하는 중..."):
                        handle(hitl_agent.invoke(Command(resume={"decisions": decisions}), hconfig))
                    st.rerun()
                except Exception as exc:
                    st.error(pv.friendly_error(exc))
        else:
            picked = example_buttons(
                "hitl", ["김팀장님께 내일 회의가 오후 3시로 바뀌었다고 메일 보내 줘", "인턴 동기들에게 금요일 점심 같이 먹자고 메일 보내 줘"]
            )
            hq = st.chat_input("메일 보내기를 부탁해 보세요", key="hitl_input") or picked
            if hq:
                try:
                    with st.spinner("에이전트가 메일 초안을 만드는 중..."):
                        handle(hitl_agent.invoke({"messages": [{"role": "user", "content": hq}]}, hconfig))
                    st.rerun()
                except Exception as exc:
                    st.error(pv.friendly_error(exc))
