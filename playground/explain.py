"""⑥ 원리 보기 탭에서 쓰는 계산: 조각 나누기 그림, 간이 임베딩, 2차원 지도, 유사도."""

from __future__ import annotations

import hashlib
import html
import math
import re

import numpy as np

# 의미가 다른 세 묶음(휴가, 출장 경비, IT 보안)의 짧은 문장. 지도에서 묶음끼리 모이는지 보기 좋습니다.
EXAMPLE_SENTENCES = [
    "연차는 사용일 3일 전까지 인사 시스템에서 신청합니다.",
    "남은 휴가는 다음 해 3월까지 이월할 수 있습니다.",
    "오후 반차는 14시부터 18시까지입니다.",
    "출장 숙박비는 서울 기준 1박 12만 원까지 지원합니다.",
    "교통비 영수증은 출장 후 일주일 안에 제출해 정산합니다.",
    "식비는 하루 3만 원까지 법인카드로 결제합니다.",
    "회사 노트북을 잃어버리면 즉시 보안팀에 신고합니다.",
    "비밀번호는 90일마다 바꾸고 다른 사람과 공유하지 않습니다.",
    "외부 USB 저장장치는 보안 승인 후에만 쓸 수 있습니다.",
]
EXAMPLE_QUERY = "휴가 쓰려면 언제까지 신청해야 해?"

LOCAL_DIM = 256


# ---------------------------------------------------------------- 1. 조각 나누기 그림


def chunk_html(chunks, max_chunks: int = 12) -> str:
    """조각을 상자로 그리고, 앞 조각과 겹치는 앞부분을 노란 형광펜으로 칠합니다."""
    boxes = []
    prev_end = None
    for c in chunks[:max_chunks]:
        text = c.page_content
        start = c.metadata.get("start_index", -1)
        overlap = 0
        if prev_end is not None and start >= 0 and prev_end > start:
            overlap = min(prev_end - start, len(text))
        prev_end = start + len(text) if start >= 0 else None
        head = html.escape(text[:overlap]).replace("\n", "<br>")
        body = html.escape(text[overlap:]).replace("\n", "<br>")
        if head:
            head = f'<mark style="background:#FFE58A;color:#222;padding:0 1px">{head}</mark>'
        tag = f" · 앞 조각과 {overlap}자 겹침" if overlap else ""
        boxes.append(
            '<div style="border:1px solid rgba(128,128,128,.45);border-radius:6px;padding:8px 10px;margin:0 0 8px 0;'
            'font-size:13px;line-height:1.55">'
            f'<div style="font-size:12px;opacity:.7;margin-bottom:4px">조각 {c.metadata.get("chunk")} · {len(text)}자{tag}</div>'
            f"{head}{body}</div>"
        )
    return "".join(boxes)


# ---------------------------------------------------------------- 2. 문장을 숫자 벡터로


def _grams(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.lower()).strip()
    words = [w for w in re.split(r"[^0-9a-z가-힣]+", text) if w]
    grams = []
    for w in words:
        grams += [w[i : i + 2] for i in range(len(w) - 1)] or [w]
    return grams


def _slot(gram: str) -> int:
    return hashlib.md5(gram.encode("utf-8")).digest()[0] % LOCAL_DIM


def local_embed(texts: list[str]) -> np.ndarray:
    """키 없이 쓰는 체험용 간이 벡터.

    글자 2개 묶음을 해시로 256칸 중 한 칸에 더합니다(드문 묶음일수록 크게). 글자가 겹치는 문장끼리 가까워지지만,
    진짜 임베딩 모델처럼 뜻(휴가 = 연차)까지 알지는 못합니다.
    """
    docs = [_grams(t) for t in texts]
    df: dict[str, int] = {}
    for g in docs:
        for gram in set(g):
            df[gram] = df.get(gram, 0) + 1
    n = len(docs)
    vecs = np.zeros((n, LOCAL_DIM))
    for row, grams in enumerate(docs):
        for gram in grams:
            vecs[row, _slot(gram)] += math.log((n + 1) / (df[gram] + 0.5))
    return _normalize(vecs)


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def real_embed(embeddings, texts: list[str], query: str) -> tuple[np.ndarray, np.ndarray]:
    """임베딩 모델(OpenAI, Gemini)로 문장들과 질문을 벡터로 바꿉니다."""
    docs = np.array(embeddings.embed_documents(texts), dtype=float)
    q = np.array(embeddings.embed_query(query), dtype=float)[None, :]
    return _normalize(docs), _normalize(q)


def local_embed_with_query(texts: list[str], query: str) -> tuple[np.ndarray, np.ndarray]:
    vecs = local_embed(texts + [query])
    return vecs[:-1], vecs[-1:]


# ---------------------------------------------------------------- 3. 2차원 지도, 4. 유사도


def project_2d(doc_vecs: np.ndarray, query_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """PCA로 수백~수천 차원을 2차원으로 줄입니다. 세 번째 값은 2차원이 담은 정보 비율(%)."""
    allv = np.vstack([doc_vecs, query_vec])
    centered = allv - allv.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    xy = centered @ vt[:2].T
    if xy.shape[1] < 2:
        xy = np.hstack([xy, np.zeros((xy.shape[0], 2 - xy.shape[1]))])
    var = s**2
    kept = float(var[:2].sum() / var.sum() * 100) if var.sum() else 100.0
    return xy[:-1], xy[-1], kept


def cosine(doc_vecs: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    """벡터 길이를 1로 맞춰 두었으므로 내적이 곧 코사인 유사도입니다."""
    return doc_vecs @ query_vec[0]
