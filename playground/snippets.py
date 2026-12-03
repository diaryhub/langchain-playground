"""각 탭의 '핵심 코드' 펼치기에 보여 줄 예시 코드."""

AGENT = '''from langchain.agents import create_agent
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """도시의 현재 기온을 조회합니다."""
    ...

agent = create_agent("openai:gpt-6.2-sol", tools=[get_weather, calculator],
                     system_prompt="너는 도구를 쓰는 비서야")

# stream_mode="updates": 도구 호출, 도구 결과, 답변을 단계마다 받습니다.
for chunk in agent.stream({"messages": [{"role": "user", "content": "부산 기온은?"}]},
                          stream_mode="updates"):
    print(chunk)
'''

MEMORY = '''from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(model, tools=[], checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "user-1"}}   # 대화방 번호
agent.invoke({"messages": [{"role": "user", "content": "제 이름은 김인턴이에요"}]}, config)
agent.invoke({"messages": [{"role": "user", "content": "제 이름이 뭐죠?"}]}, config)
# 같은 thread_id라서 앞의 대화를 기억합니다.
'''

RAG = '''from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore

chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100).split_documents(docs)
vector_store = InMemoryVectorStore.from_documents(chunks, embeddings)

@tool
def retrieve_context(query: str) -> str:
    """질문과 관련된 사내 문서를 검색합니다."""
    found = vector_store.similarity_search(query, k=3)
    return "\\n\\n".join(d.page_content for d in found)

agent = create_agent(model, [retrieve_context], system_prompt="먼저 검색한 뒤 답변하세요")
'''

BRANCH = '''class RouteState(TypedDict):
    question: str
    category: str
    answer: str

def classify(state):          # 구조화된 출력으로 code / doc / chat 중 하나를 고름
    result = llm.with_structured_output(Classification).invoke(state["question"])
    return {"category": result.category}

g = StateGraph(RouteState)
g.add_node("classify", classify)
g.add_node("code", answer_code)
g.add_node("doc", answer_doc)
g.add_node("chat", answer_chat)
g.add_edge(START, "classify")
g.add_conditional_edges("classify", lambda s: s["category"], ["code", "doc", "chat"])
for name in ["code", "doc", "chat"]:
    g.add_edge(name, END)
graph = g.compile()
'''

PARALLEL = '''class ParallelState(TypedDict):
    query: str
    sources: list[str]
    results: Annotated[list[str], operator.add]   # 리듀서: 동시에 와도 이어 붙임
    answer: str

def fan_out(state):
    return [Send("search", {"query": state["query"], "source": s}) for s in state["sources"]]

g = StateGraph(ParallelState)
g.add_node("search", search)       # Send에 담긴 값을 입력으로 받음
g.add_node("merge", merge)         # 모든 search가 끝나면 결과를 합쳐 답변
g.add_conditional_edges(START, fan_out, ["search"])
g.add_edge("search", "merge")
g.add_edge("merge", END)
'''

HITL = '''from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import Command

agent = create_agent(model, tools=[send_email],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_email": True})],
    checkpointer=InMemorySaver())          # 멈춘 상태를 저장하려면 꼭 필요

result = agent.invoke({"messages": [...]}, config)
if "__interrupt__" in result:             # send_email 실행 직전에 멈춤
    agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    # 수정: {"type": "edit", "edited_action": {"name": "send_email", "args": {...}}}
    # 거절: {"type": "reject", "message": "보내지 마세요"}
'''
