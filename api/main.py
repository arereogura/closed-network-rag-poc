"""RAG API。

POST /ask     {"question": "...", "corpus": "naiki"|"sme", "strategy": "...", "top_k": 5}
POST /search  同じボディ。検索のみ行いチャンク本文まで返す（評価1層目用）
GET  /corpora 利用可能なコーパスと戦略
GET  /health

corpus を省略すると naiki（社内規程）。既存クライアントの挙動は変わらない。
"""
import math
import os
import re
import time
from collections import Counter

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny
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

# ガイドラインは条文ではなく節で構成され、「規程内に」という言い回しも合わない。
# naiki 側の文字列は1文字も変えていない（旧実測との比較可能性を保つため）。
# 出典を書かせる指示は外した。固定長チャンクは payload に見出しを持たないため、
# 「節の見出しを出典に書け」は存在しない情報を求める指示になり、モデルは本文から
# 見出しらしい行を拾って捏造していた（実測: 全出典が実在した質問 3/15）。
# 出典はアプリ側が sources[] として機械的に付ける。
SME_SYSTEM_PROMPT = """あなたは「中小企業の情報セキュリティ対策ガイドライン第4.0版」に関する質問に答えるアシスタントです。
以下のルールを厳守してください:
- 提供された「参照文書」の内容のみに基づいて回答する
- 参照文書に書かれていない事実（数値・期限・頻度・手順・制度名・機関名）を追加しない。一般に正しくても書かない
- 質問の言い回しが参照文書と違っても、関連する記述があればそれに基づいて答える。
  文言が一致しないことを理由に「記載が見つかりません」と答えてはいけない
- 「ガイドライン内に該当する記載が見つかりませんでした」と答えてよいのは、参照文書に関連する記述がまったく無い場合に限る
- 「出典」は書かないこと。出典はシステムが自動で付記する"""

# コーパスごとに独立したコレクションを引く。naiki の prefix を "docs" のままに
# しているのは、既存の docs_fixed / docs_article を作り直さずに済ませるため。
CORPORA = {
    "naiki": {"prefix": "docs", "strategies": ("fixed", "article"), "system": SYSTEM_PROMPT},
    "sme": {"prefix": "sme", "strategies": ("fixed", "section"), "system": SME_SYSTEM_PROMPT},
}


def resolve(corpus: str, strategy: str) -> tuple[str, str]:
    """(コレクション名, システムプロンプト) を返す。不正な組み合わせは400。"""
    spec = CORPORA.get(corpus)
    if spec is None:
        raise HTTPException(400, f"corpus は {' か '.join(CORPORA)}")
    if strategy not in spec["strategies"]:
        raise HTTPException(
            400, f"corpus={corpus} の strategy は {' か '.join(spec['strategies'])}"
        )
    return f"{spec['prefix']}_{strategy}", spec["system"]


# --- 検索手法。いずれも既定オフで、既存の呼び出しは素の密ベクトル検索を通る ---

def mmr_select(qvec: np.ndarray, cands: list, k: int, lam: float) -> list:
    """MMR: 質問との近さと、既に選んだものとの遠さを両立させて k 件選ぶ。

    節分割の失敗は「上位5件が同じ話題で埋まる」形で起きていた（Q6 は top-5 が
    全て資産ベースのリスク分析まわりで、①〜④のうち1つしか入らなかった）。
    冗長な候補を弾いて別の観点を入れれば、文脈を増やさずに Recall が上がるはず。
    """
    V = np.array([c.vector for c in cands], dtype=np.float32)  # 投入時に正規化済み
    sim_q = V @ qvec
    selected, remaining = [], list(range(len(cands)))
    while remaining and len(selected) < k:
        if not selected:
            i = max(remaining, key=lambda j: sim_q[j])
        else:
            S = V[selected]
            i = max(remaining, key=lambda j: lam * sim_q[j] - (1 - lam) * float((V[j] @ S.T).max()))
        selected.append(i)
        remaining.remove(i)
    return [cands[i] for i in selected]


def char_ngrams(text: str, n: int = 2) -> list:
    """日本語向けの分かち書き代替。文字bigramならMeCab等の辞書に依存しない。"""
    t = re.sub(r"\s+", "", text)
    return [t[i:i + n] for i in range(max(0, len(t) - n + 1))]


_BM25_CACHE: dict = {}


def get_bm25(collection: str) -> dict:
    """コレクション全件から BM25 索引を作る（初回のみ。数百件なので一瞬）。"""
    if collection in _BM25_CACHE:
        return _BM25_CACHE[collection]
    docs, offset = [], None
    while True:
        recs, offset = qdrant.scroll(
            collection_name=collection, limit=256, offset=offset, with_payload=True
        )
        docs.extend(recs)
        if offset is None:
            break
    toks = [char_ngrams(d.payload["text"]) for d in docs]
    df = Counter()
    for t in toks:
        df.update(set(t))
    n = len(docs)
    idx = {
        "docs": docs,
        "tf": [Counter(t) for t in toks],
        "len": [len(t) for t in toks],
        "avgdl": (sum(len(t) for t in toks) / n) if n else 0.0,
        "idf": {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()},
    }
    _BM25_CACHE[collection] = idx
    return idx


def bm25_rank(collection: str, question: str, k: int) -> list:
    """BM25 の上位 k 件を (point, score) で返す。"""
    idx = get_bm25(collection)
    q = char_ngrams(question)
    k1, b = 1.5, 0.75
    scores = []
    for i, tf in enumerate(idx["tf"]):
        dl = idx["len"][i]
        s = 0.0
        for w in q:
            f = tf.get(w, 0)
            if not f:
                continue
            s += idx["idf"].get(w, 0.0) * f * (k1 + 1) / (
                f + k1 * (1 - b + b * dl / (idx["avgdl"] or 1))
            )
        scores.append(s)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [(idx["docs"][i], scores[i]) for i in order]


def rrf_fuse(rankings: list, k: int, c: int = 60) -> list:
    """Reciprocal Rank Fusion。スコアの尺度が違う複数の順位を混ぜる定番手法。"""
    agg: dict = {}
    keep: dict = {}
    for ranking in rankings:
        for rank, p in enumerate(ranking, start=1):
            pid = p.id
            agg[pid] = agg.get(pid, 0.0) + 1.0 / (c + rank)
            keep.setdefault(pid, p)
    best = sorted(agg, key=lambda pid: -agg[pid])[:k]
    return [keep[pid] for pid in best]


_RERANKER = None


def get_reranker():
    """クロスエンコーダのリランカー。初回はモデルDLがあるので遅延ロード。"""
    global _RERANKER
    if _RERANKER is None:
        from sentence_transformers import CrossEncoder
        _RERANKER = CrossEncoder(os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"))
    return _RERANKER


class _Hit:
    """qdrant の ScoredPoint と scroll の Record を同じ形で扱うための薄い箱。"""

    __slots__ = ("id", "payload", "score", "vector")

    def __init__(self, id, payload, score=0.0, vector=None):
        self.id, self.payload, self.score, self.vector = id, payload, score, vector


def retrieve(collection: str, question: str, top_k: int, *,
             mmr: float, fetch_k: int, hybrid: bool, rerank: bool) -> list:
    """密ベクトル検索を土台に、MMR / ハイブリッド / リランクを重ねる。

    いずれもオフなら qdrant.search をそのまま返すので、既存の実測は再現できる。
    """
    need_pool = mmr > 0 or hybrid or rerank
    limit = max(fetch_k, top_k) if need_pool else top_k
    dense = qdrant.search(
        collection_name=collection,
        query_vector=embedder.encode(question, normalize_embeddings=True).tolist(),
        limit=limit,
        with_payload=True,
        with_vectors=(mmr > 0),
    )
    cands = [_Hit(h.id, h.payload, h.score, getattr(h, "vector", None)) for h in dense]

    if hybrid:
        lex = [_Hit(d.id, d.payload, s) for d, s in bm25_rank(collection, question, limit)]
        cands = rrf_fuse([cands, lex], limit)

    if rerank:
        ce = get_reranker()
        pairs = [(question, c.payload["text"]) for c in cands]
        for c, s in zip(cands, ce.predict(pairs)):
            c.score = float(s)
        cands.sort(key=lambda c: -c.score)

    if mmr > 0:
        qvec = np.array(embedder.encode(question, normalize_embeddings=True), dtype=np.float32)
        # ハイブリッド/リランク後は vector が欠けうるので、欠けたものは MMR 対象外
        with_vec = [c for c in cands if c.vector is not None]
        if with_vec:
            cands = mmr_select(qvec, with_vec, top_k, mmr)

    return cands[:top_k]


def _plain(hits: list) -> list:
    return [
        {"label": build_source_label(h.payload), "text": h.payload["text"],
         "score": round(h.score, 4)}
        for h in hits
    ]


def expand_hits(collection: str, hits: list, expand: int) -> list:
    """親子チャンク: ヒットした節の前後 expand 件を文書順で連結する。

    節分割は「見出し＋箇条書き」を別チャンクに切ってしまうため、見出しだけが
    検索に引っかかり、肝心の項目が top_k に入らないという失敗が起きる。
    検索は節のまま（＝ヒット順位は落とさない）で、生成に渡す文脈だけ広げる。

    連続する seq は1ブロックにまとめる。expand=0 なら何もしない。
    payload に seq が無いコレクション（naiki）では呼ばれても素通りする。
    """
    if expand <= 0:
        return _plain(hits)

    seqs = [h.payload.get("seq") for h in hits]
    if any(s is None for s in seqs):
        return _plain(hits)

    wanted = sorted({s + d for s in seqs for d in range(-expand, expand + 1) if s + d >= 0})
    records, _ = qdrant.scroll(
        collection_name=collection,
        scroll_filter=Filter(must=[FieldCondition(key="seq", match=MatchAny(any=wanted))]),
        limit=len(wanted),
        with_payload=True,
    )
    by_seq = {r.payload["seq"]: r.payload for r in records}
    best = {s: h.score for s, h in zip(seqs, hits)}

    # 連続する seq を1ブロックに束ねる
    blocks, run = [], []
    for s in sorted(by_seq):
        if run and s != run[-1] + 1:
            blocks.append(run)
            run = []
        run.append(s)
    if run:
        blocks.append(run)

    out = []
    for run in blocks:
        payloads = [by_seq[s] for s in run]
        anchors = [s for s in run if s in best]
        label = build_source_label(payloads[0])
        if len(run) > 1:
            label += f" 〜 {payloads[-1].get('section_title', '')}（{len(run)}節）"
        out.append({
            "label": label,
            "text": "\n".join(p["text"] for p in payloads),
            "score": round(max(best[s] for s in anchors), 4) if anchors else None,
        })
    out.sort(key=lambda b: (b["score"] is None, -(b["score"] or 0)))
    return out


class AskRequest(BaseModel):
    question: str
    corpus: str = "naiki"
    strategy: str = "article"
    top_k: int = 5
    expand: int = 0
    # 以下はすべて既定オフ。省略時は素の密ベクトル検索。
    mmr: float = 0.0      # >0 で MMR。値は λ（1.0で質問との近さのみ、0.5前後で多様性重視）
    fetch_k: int = 30     # MMR/ハイブリッド/リランクの候補プール
    hybrid: bool = False  # BM25(文字bigram) と RRF で融合
    rerank: bool = False  # クロスエンコーダで並べ替え


class SearchRequest(BaseModel):
    question: str
    corpus: str = "naiki"
    strategy: str = "article"
    top_k: int = 5
    expand: int = 0
    # 以下はすべて既定オフ。省略時は素の密ベクトル検索。
    mmr: float = 0.0      # >0 で MMR。値は λ（1.0で質問との近さのみ、0.5前後で多様性重視）
    fetch_k: int = 30     # MMR/ハイブリッド/リランクの候補プール
    hybrid: bool = False  # BM25(文字bigram) と RRF で融合
    rerank: bool = False  # クロスエンコーダで並べ替え


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/corpora")
def corpora():
    return {
        name: {"collections": [f"{s['prefix']}_{st}" for st in s["strategies"]],
               "strategies": list(s["strategies"])}
        for name, s in CORPORA.items()
    }


@app.post("/search")
def search(req: SearchRequest):
    """検索のみ実行し、チャンク本文まで返す。評価1層目（Recall@k）用。"""
    collection, _ = resolve(req.corpus, req.strategy)
    hits = retrieve(collection, req.question, req.top_k, mmr=req.mmr,
                    fetch_k=req.fetch_k, hybrid=req.hybrid, rerank=req.rerank)
    return {"hits": expand_hits(collection, hits, req.expand)}


@app.post("/ask")
async def ask(req: AskRequest):
    collection, system_prompt = resolve(req.corpus, req.strategy)

    t0 = time.time()

    # 1. 検索
    hits = retrieve(collection, req.question, req.top_k, mmr=req.mmr,
                    fetch_k=req.fetch_k, hybrid=req.hybrid, rerank=req.rerank)
    t_search = time.time() - t0

    blocks = expand_hits(collection, hits, req.expand)
    contexts = []
    sources = []
    for b in blocks:
        contexts.append(f"【{b['label']}】\n{b['text']}")
        sources.append({"label": b["label"], "score": b["score"]})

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
                    {"role": "system", "content": system_prompt},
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
        "corpus": req.corpus,
        "strategy": req.strategy,
        "timing": {
            "search_sec": round(t_search, 3),
            "total_sec": round(time.time() - t0, 3),
        },
        "usage": body.get("usage", {}),
    }
