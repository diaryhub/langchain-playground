"""문서 검색(RAG) 탭에서 쓰는 문서 읽기, 분할, 검색."""

from __future__ import annotations

import io
import math
import re

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_file(name: str, data: bytes) -> list[Document]:
    """PDF는 페이지마다, 텍스트(.txt, .md)는 파일 하나를 Document로 만듭니다."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [
            Document(page_content=page.extract_text() or "", metadata={"source": name, "page": i + 1})
            for i, page in enumerate(reader.pages)
        ]
    text = data.decode("utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": name})]


def split(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    chunks = splitter.split_documents([d for d in docs if d.page_content.strip()])
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk"] = i + 1
    return chunks


def _bigrams(text: str) -> set[str]:
    text = re.sub(r"\s+", "", text.lower())
    return {text[i : i + 2] for i in range(len(text) - 1)}


class KeywordIndex:
    """임베딩 없이 글자 2개 묶음이 얼마나 겹치는지로 찾는 간단한 검색."""

    kind = "키워드 검색 (글자 겹침)"

    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        self.grams = [_bigrams(c.page_content) for c in chunks]
        n = len(chunks)
        df: dict[str, int] = {}
        for g in self.grams:
            for gram in g:
                df[gram] = df.get(gram, 0) + 1
        # 여러 조각에 흔한 글자 묶음(조사 등)은 덜 중요하게 봅니다.
        self.idf = {gram: math.log((n + 1) / (cnt + 0.5)) for gram, cnt in df.items()}
        self.default_idf = math.log((n + 1) / 0.5)

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        q = _bigrams(query)
        if not q:
            return []
        weight = {gram: self.idf.get(gram, self.default_idf) for gram in q}
        total = sum(weight.values()) or 1.0
        scored = [
            (c, sum(weight[gram] for gram in q & g) / total) for c, g in zip(self.chunks, self.grams)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


class VectorIndex:
    """임베딩 벡터의 유사도로 찾는 의미 검색."""

    kind = "의미 검색 (임베딩)"

    def __init__(self, chunks: list[Document], embeddings):
        self.store = InMemoryVectorStore.from_documents(chunks, embeddings)

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        return self.store.similarity_search_with_score(query, k=k)


def build_index(chunks: list[Document], embeddings) -> KeywordIndex | VectorIndex:
    if embeddings is None:
        return KeywordIndex(chunks)
    return VectorIndex(chunks, embeddings)
