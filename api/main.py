"""RAG API。

POST /ask {"question": "...", "strategy": "article"|"fixed", "top_k": 5}
GET  /health
"""
import os
import re
import time

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from chunking import build_source_label


def _normalize_vllm_url(url: str) -> str:
    """末尾スラッシュを落とし、/v1 が無ければ補う。"""
    url = url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


# VLLM_BASE_URL（.env 経由）優先。旧 VLLM_URL も後方互換で受ける。
VLLM_URL = _normalize_vllm_url(
    os.environ.get("VLLM_BASE_URL")
    or os.environ.get("VLLM_URL")
    or "http://localhost:8000/v1"
)
VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "")
VLLM_HEADERS = {"Authorization": f"Bearer {VLLM_API_KEY}"} if VLLM_API_KEY else {}
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3-14B-AWQ")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
# Qwen3 は既定で <think> を content に混ぜるため既定オフ
ENABLE_THINKING = os.environ.get("ENABLE_THINKING", "false").lower() == "true"

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

app = FastAPI(title="社内文書RAG PoC")

print(f"[api] 埋め込みモデルをロード中: {EMBED_MODEL}")
embedder = SentenceTransformer(EMBED_MODEL)
qdrant = QdrantClient(url=QDRANT_URL)

SYSTEM_PROMPT = """あなたは社内規程に関する質問に答えるアシスタントです。
以下のルールを厳守してください:
- 提供された「参照文書」の内容のみに基づいて回答する
- 参照文書に答えがない場合は「規程内に該当する記載が見つかりませんでした」と答える
- 回答の最後に、根拠にした条文を「出典:」として列挙する
- 推測や一般論で補完しない"""


class AskRequest(BaseModel):
    question: str
    strategy: str = "article"
    top_k: int = 5


class SearchRequest(BaseModel):
    question: str
    strategy: str = "article"
    top_k: int = 5


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(req: SearchRequest):
    """検索のみ実行し、チャンク本文まで返す。評価1層目（Recall@k）用。"""
    if req.strategy not in ("article", "fixed"):
        raise HTTPException(400, "strategy は article か fixed")

    qvec = embedder.encode(req.question, normalize_embeddings=True).tolist()
    hits = qdrant.search(
        collection_name=f"docs_{req.strategy}",
        query_vector=qvec,
        limit=req.top_k,
        with_payload=True,
    )
    return {
        "hits": [
            {
                "label": build_source_label(h.payload),
                "text": h.payload["text"],
                "score": round(h.score, 4),
            }
            for h in hits
        ]
    }


@app.post("/ask")
async def ask(req: AskRequest):
    if req.strategy not in ("article", "fixed"):
        raise HTTPException(400, "strategy は article か fixed")

    t0 = time.time()

    # 1. 検索
    qvec = embedder.encode(req.question, normalize_embeddings=True).tolist()
    hits = qdrant.search(
        collection_name=f"docs_{req.strategy}",
        query_vector=qvec,
        limit=req.top_k,
        with_payload=True,
    )
    t_search = time.time() - t0

    contexts = []
    sources = []
    for h in hits:
        p = h.payload
        label = build_source_label(p)
        contexts.append(f"【{label}】\n{p['text']}")
        sources.append({"label": label, "score": round(h.score, 4)})

    # 2. 生成
    user_prompt = (
        "## 参照文書\n" + "\n\n".join(contexts) + f"\n\n## 質問\n{req.question}"
    )
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            f"{VLLM_URL}/chat/completions",
            headers=VLLM_HEADERS,
            json={
                "model": MODEL_NAME,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING},
            },
        )
    if resp.status_code != 200:
        raise HTTPException(502, f"vLLM error: {resp.text[:300]}")
    body = resp.json()

    # enable_thinking を無視するサーバー向けの保険
    answer = THINK_RE.sub("", body["choices"][0]["message"]["content"]).strip()

    return {
        "answer": answer,
        "sources": sources,
        "strategy": req.strategy,
        "timing": {
            "search_sec": round(t_search, 3),
            "total_sec": round(time.time() - t0, 3),
        },
        "usage": body.get("usage", {}),
    }
