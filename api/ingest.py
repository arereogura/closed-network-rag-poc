"""data/ 配下の .md/.txt を読み込み、2戦略それぞれのコレクションへ投入する。

実行:
  docker compose run --rm api python ingest.py            # 両戦略
  docker compose run --rm api python ingest.py --strategy article
"""
import argparse
import glob
import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from chunking import chunk_article, chunk_fixed

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
DATA_DIR = os.environ.get("DATA_DIR", "/data")

STRATEGIES = {
    "fixed": chunk_fixed,
    "article": chunk_article,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="all")
    args = ap.parse_args()
    targets = list(STRATEGIES) if args.strategy == "all" else [args.strategy]

    files = sorted(glob.glob(f"{DATA_DIR}/*.md") + glob.glob(f"{DATA_DIR}/*.txt"))
    if not files:
        raise SystemExit(f"{DATA_DIR} に .md/.txt がありません")
    print(f"[ingest] 文書 {len(files)} 件: {[os.path.basename(f) for f in files]}")

    print(f"[ingest] 埋め込みモデルをロード中: {EMBED_MODEL}（初回はDLで数分）")
    model = SentenceTransformer(EMBED_MODEL)
    dim = model.get_sentence_embedding_dimension()

    client = QdrantClient(url=QDRANT_URL)

    for strategy in targets:
        collection = f"docs_{strategy}"
        client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

        all_chunks = []
        for path in files:
            doc_name = os.path.splitext(os.path.basename(path))[0]
            with open(path, encoding="utf-8") as f:
                text = f.read()
            all_chunks.extend(STRATEGIES[strategy](text, doc_name))

        print(f"[ingest] {strategy}: {len(all_chunks)} チャンクを埋め込み中...")
        vectors = model.encode(
            [c.text for c in all_chunks],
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
            for c, vec in zip(all_chunks, vectors)
        ]
        client.upsert(collection_name=collection, points=points)
        print(f"[ingest] {strategy}: {collection} へ {len(points)} 件投入完了")

    print("[ingest] done")


if __name__ == "__main__":
    main()
