"""문서 검색(RAG) 탭에서 쓰는 문서 읽기, 분할, 검색."""

from __future__ import annotations

import io
import math
import re
from collections import Counter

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


def _tokens(text: str) -> list[str]:
    """띄어쓰기로 나눈 단어를 다시 두 글자씩 잘라 검색 단위로 씁니다.

    한국어는 '연차는', '연차를'처럼 조사가 붙어 단어 그대로는 잘 안 맞습니다.
    두 글자 단위(바이그램)로 자르면 '연차'가 공통으로 남아 찾을 수 있습니다.
    """
    tokens: list[str] = []
    for word in re.findall(r"\w+", text.lower()):
        if len(word) == 1:
            tokens.append(word)
        else:
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


class KeywordIndex:
    """BM25 키워드 검색. 검색 엔진(Elasticsearch, OpenSearch 등)이 기본으로 쓰는 점수 방식입니다.

    질문의 단어가 조각에 자주 나올수록, 다른 조각에는 드물수록 점수가 높습니다.
    실무에서는 이 키워드 검색과 임베딩 의미 검색을 함께 쓰는 하이브리드 검색이 흔합니다.
    """

    kind = "BM25 키워드 검색"
    k1, b = 1.5, 0.75  # BM25 기본값: 단어 반복의 영향, 조각 길이 보정

    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        self.docs = [_tokens(c.page_content) for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.avg_len = (sum(len(d) for d in self.docs) / len(self.docs)) if self.docs else 0.0
        n = len(self.docs)
        df = Counter(t for d in self.tf for t in d)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def _score(self, query: list[str], i: int) -> float:
        tf, length = self.tf[i], len(self.docs[i])
        score = 0.0
        for t in query:
            f = tf.get(t, 0)
            if f:
                norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
                score += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return score

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        q = _tokens(query)
        if not q or not self.chunks:
            return []
        scored = [(c, self._score(q, i)) for i, c in enumerate(self.chunks)]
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
