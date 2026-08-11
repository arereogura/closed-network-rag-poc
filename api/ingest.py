"""文書をチャンク分割し、コーパス×戦略ごとのコレクションへ投入する。

コーパスは2つある。互いに独立したコレクションを使うので混ざらない。

  naiki : data/*.md の社内規程（ダミー3本, 5,580字）
          戦略 fixed / article   → コレクション docs_fixed / docs_article
  sme   : data/sme_guideline.json（中小企業の情報セキュリティ対策ガイドライン
          第4.0版をPDFから抽出したもの, 199節 63,936字）
          戦略 fixed / section   → コレクション sme_fixed / sme_section

実行:
  docker compose run --rm api python ingest.py                    # 全コーパス×全戦略
  docker compose run --rm api python ingest.py --corpus naiki     # 社内規程だけ（従来と同じ）
  docker compose run --rm api python ingest.py --corpus sme --strategy section
"""
import argparse
import glob
import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from chunking import (Chunk, chunk_article, chunk_fixed, chunk_guideline_fixed,
                      chunk_json_section)

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
DATA_DIR = os.environ.get("DATA_DIR", "/data")
GUIDELINE_JSON = os.environ.get("GUIDELINE_JSON", f"{DATA_DIR}/sme_guideline.json")

GUIDELINE_DOC_NAME = "中小企業の情報セキュリティ対策ガイドライン第4.0版"


def _naiki_chunks(strategy: str) -> list[Chunk]:
    """data/ 配下の .md/.txt を戦略別に分割する（従来の挙動そのまま）。"""
    files = sorted(glob.glob(f"{DATA_DIR}/*.md") + glob.glob(f"{DATA_DIR}/*.txt"))
    if not files:
        raise SystemExit(f"{DATA_DIR} に .md/.txt がありません")
    print(f"[ingest] 文書 {len(files)} 件: {[os.path.basename(f) for f in files]}")

    fn = {"fixed": chunk_fixed, "article": chunk_article}[strategy]
    chunks: list[Chunk] = []
    for path in files:
        doc_name = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            text = f.read()
        chunks.extend(fn(text, doc_name))
    return chunks


def _sme_chunks(strategy: str) -> list[Chunk]:
    """抽出済みJSONを戦略別に分割する。

    fixed は「節構造を捨てたらどうなるか」のベースラインなので、
    全節を1本の文書へ連結してから固定長で切り直す。
    """
    if not os.path.exists(GUIDELINE_JSON):
        raise SystemExit(f"{GUIDELINE_JSON} がありません")
    if strategy == "section":
        return chunk_json_section(GUIDELINE_JSON)
    # 素の chunk_fixed ではなく、元節の見出しとページを payload に残す版を使う。
    # 分割位置・チャンク数は素の chunk_fixed と同一で、メタ情報だけが増える。
    return chunk_guideline_fixed(GUIDELINE_JSON)


CORPORA = {
    # prefix は既存コレクション名を変えないため naiki だけ "docs" のまま
    "naiki": {"prefix": "docs", "strategies": ["fixed", "article"], "build": _naiki_chunks},
    "sme": {"prefix": "sme", "strategies": ["fixed", "section"], "build": _sme_chunks},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=[*CORPORA, "all"], default="all")
    ap.add_argument(
        "--strategy",
        choices=["fixed", "article", "section", "all"],
        default="all",
        help="コーパスが持たない戦略を指定した場合はスキップする",
    )
    args = ap.parse_args()
    corpora = list(CORPORA) if args.corpus == "all" else [args.corpus]

    print(f"[ingest] 埋め込みモデルをロード中: {EMBED_MODEL}（初回はDLで数分）")
    model = SentenceTransformer(EMBED_MODEL)
    dim = model.get_sentence_embedding_dimension()

    client = QdrantClient(url=QDRANT_URL)

    for corpus in corpora:
        spec = CORPORA[corpus]
        targets = (
            spec["strategies"]
            if args.strategy == "all"
            else [s for s in spec["strategies"] if s == args.strategy]
        )
        if not targets:
            print(f"[ingest] {corpus}: 戦略 {args.strategy} を持たないのでスキップ")
            continue

        for strategy in targets:
            collection = f"{spec['prefix']}_{strategy}"
            chunks = spec["build"](strategy)

            client.recreate_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

            print(f"[ingest] {corpus}/{strategy}: {len(chunks)} チャンクを埋め込み中...")
            vectors = model.encode(
                [c.text for c in chunks],
                batch_size=16,
                show_progress_bar=True,
                normalize_embeddings=True,
            )

            points = [
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec.tolist(),
                    payload={"text": c.text, **c.meta},
                )
                for c, vec in zip(chunks, vectors)
            ]
            client.upsert(collection_name=collection, points=points)
            print(f"[ingest] {corpus}/{strategy}: {collection} へ {len(points)} 件投入完了")

    print("[ingest] done")


if __name__ == "__main__":
    main()
