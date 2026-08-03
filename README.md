# 社内文書RAG PoC — GPU1枚(3090)で動く閉域構成

vLLM (Qwen3-14B-AWQ) + Qdrant + bge-m3 + FastAPI。
チャンク戦略2種（固定長 vs 条文分割）の精度比較つき。

## 構成

```
docker-compose.yml
api/
  Dockerfile
  chunking.py   # fixed / article の2戦略 + 出典ラベル
  ingest.py     # data/ を埋め込み→Qdrantへ（戦略別コレクション）
  main.py       # POST /ask
data/           # ダミー規程3本（就業規則・経費精算・情報セキュリティ）
eval/
  questions.json  # 意地悪質問10問（期待キーワード・出題意図つき)
  run_eval.py     # 両戦略で実行→正答率と速度を results.json に保存
```

## 前提

- NVIDIA Driver + nvidia-container-toolkit 導入済み
- 3090 のVRAMが空いていること（モデル約10GB + KVキャッシュ）

## 検証手順

```bash
# 1. 起動（初回はモデルDLで15〜30分。vLLMのhealthcheckが通るまで待つ）
docker compose up -d
docker compose logs -f vllm     # "Application startup complete" を確認

# 2. 文書取込（初回はbge-m3のDLあり。両戦略のコレクションを作る）
docker compose run --rm api python ingest.py

# 3. 疎通確認
curl -s localhost:8080/ask -X POST -H 'Content-Type: application/json' \
  -d '{"question":"有給休暇は翌年に繰り越せますか？","strategy":"article"}' | jq

# 4. 評価（ホスト側。要 pip install httpx）
python eval/run_eval.py
```

## 計測ポイント（記事用）

- 固定長 vs 条文分割の正答率差（run_evalが自動集計）
- Q8は条番号衝突（就業規則11条 vs セキュリティ規程11条）、Q10はハルシネーション耐性のテスト
- レスポンスの `timing` / `usage` からスループット試算
- 同時アクセス劣化: `for i in 1 2 3; do curl ... & done; wait`

## VRAMが厳しい場合の逃げ道

- `--max-model-len 4096` に下げる
- モデルを `Qwen/Qwen2.5-7B-Instruct-AWQ` に差し替え（served-model-nameはそのまま）

## 次のステップ

- Nuxtチャット UI（デモの見栄え用）
- 親子チャンク（検索=条文、生成コンテキスト=章全体）
- 電気代 vs GPT-4o API課金の損益分岐試算
