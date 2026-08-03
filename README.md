# 社内文書RAG PoC — GPU1枚(3090)で動く閉域構成

vLLM (Qwen3-14B-AWQ) + Qdrant + bge-m3 + FastAPI。文書を外部に出さない閉域構成の実測記録。

チャンク戦略2種（固定長 vs 条文分割）を比較したが、**評価を作り直したら差は消えた**。
経緯と実測値の解説: https://zenn.dev/dowjapan/articles/closed-network-rag

## 実測サマリ

| 指標 | 固定長分割 | 条文分割 |
|---|---|---|
| 旧評価（期待キーワードの部分一致、5回平均） | 6.0/10 | 6.8/10 |
| 新評価 1層目 検索 Recall@k（5回とも同一） | **13/13 (100%)** | **13/13 (100%)** |
| 新評価 2層目 生成の必須事実（5回平均） | 16.8/23 (73%) | 16.8/23 (73%) |

- **検索は一度も失敗していない。**失敗は全て生成側で、5回とも両戦略が同じ4項目（条件・例外の脱落）を落とした
- 旧評価が示した「条文分割が有利」という差は、物差しを直すと消えた
- 応答時間: 評価10問の中央値 5.08秒（最小1.45 / 最大8.75）。同時5ユーザーで12.5秒
- 消費電力: アイドル88.1W / 推論中279.5W（GPU使用率40%）。月額の98%以上がアイドル電力

生データは `eval/results/` に全て入っている。

## 構成

```
docker-compose.yml   # qdrant + api。vllm は profile "local-gpu" 指定時のみ起動
.env.example         # VLLM_BASE_URL / VLLM_API_KEY
api/
  Dockerfile
  chunking.py        # fixed / article の2戦略 + 出典ラベル
  ingest.py          # data/ を埋め込み→Qdrantへ（戦略別コレクション）
  main.py            # POST /ask（検索+生成）, POST /search（検索のみ）, GET /health
data/                # ダミー規程3本（就業規則・経費精算・情報セキュリティ、計5,580字）
eval/
  questions.json     # 旧評価セット（期待キーワードのみ）
  run_eval.py        # 旧評価: キーワード部分一致で単一の○/×
  questions_v2.json  # 新評価セット（根拠条文 + 必須事実 + anchor）
  run_eval_v2.py     # 新評価: 3層（検索Recall@k / 生成の必須事実 / 評価セット自身の検査）
  measure.py         # 応答時間と同時アクセス劣化
  measure_power.sh   # GPU消費電力（GPUサーバー上で実行）
  results/           # 実測の生データ一式
```

## 3層評価とは

旧評価は「期待キーワードが回答文字列に含まれるか」だけを見ていた。このため
**(a) 検索の失敗と生成の失敗が区別できず、(b) 根拠条文に存在しない語を期待キーワードに書いても気づけなかった**。
実際 Q7 の期待キーワード `禁止` は根拠条文（情報セキュリティ規程 第9条）の本文に存在せず、
原文に忠実に答えるほど不正解になる評価になっていた。

`run_eval_v2.py` はこれを3層に分ける。

1. **検索 Recall@k** — 根拠条文が top_k に入ったか。LLMを介さないので決定的で、モデルを差し替えても比較できる
2. **生成の必須事実** — 「回答に含まれているべき事実」ごとに別LLMで yes/no 判定。表記揺れで落とさず、条件の脱落は検出する
3. **評価セット自身の検査** — anchor が**その問題の根拠条文の本文に**実在するか。実行前に走り、違反があれば `exit 1` で止まる

3層目は文書全体ではなく根拠条文単位で検査するのが要点。「禁止」は同じ規程の別条文には存在するため、
文書全体を対象にすると素通りする。

## 前提

構成は2通り。

- **GPUサーバー上で全部動かす（閉域）**: NVIDIA Driver + nvidia-container-toolkit、VRAM 24GB程度
- **別ホストのvLLMに繋ぐ**: `.env` の `VLLM_BASE_URL` を向けるだけ。api と qdrant はGPU不要

## 検証手順

```bash
cp .env.example .env    # VLLM_BASE_URL を実環境に合わせる

# 1a. 別ホストの vLLM を使う場合（qdrant + api のみ起動）
docker compose up -d

# 1b. 同一ホストで vLLM も立てる場合（要GPU。初回はモデルDLで15〜30分）
docker compose --profile local-gpu up -d
docker compose logs -f vllm     # "Application startup complete" を確認

# 2. 文書取込（初回はbge-m3のDLあり。両戦略のコレクションを作る）
docker compose run --rm api python ingest.py

# 3. 疎通確認
curl -s localhost:8080/ask -X POST -H 'Content-Type: application/json' \
  -d '{"question":"有給休暇は翌年に繰り越せますか？","strategy":"article"}' | jq

# 4. 評価（ホスト側。要 pip install httpx）
python3 eval/run_eval_v2.py      # 3層評価（推奨）
python3 eval/run_eval.py         # 旧評価（比較用に残してある）

# 5. 速度・電力の計測
python3 eval/measure.py out.json           # 応答時間と同時アクセス
sh eval/measure_power.sh idle 30           # GPUサーバー上で実行
sh eval/measure_power.sh busy 60           # 実行中に別マシンから負荷を流すこと
```

## この検証の限界

- **コーパスが小さすぎて検索がほとんど仕事をしていない。**固定長は全15チャンク、条文分割は全59チャンク。
  top_k=5 は固定長でコーパスの33%を毎回投入している。実運用規模では検索の再現率が支配的になる
- **top_k を揃えたため投入文字数が揃っていない。**固定長は平均452字×5、条文分割は93字×5で約4.9倍の差がある
- **2層目の判定にRAG本体と同じモデルを使っている。**自分の出力を自分で採点する構造的バイアスがある。
  判定モデル名とプロンプトは `v2_*.json` の `judge_model` / `judge_system` に保存してあるので追試は可能

## VRAMが厳しい場合

- `--max-model-len` を下げる（実サーバーは 22768 で動作）
- より小さいモデルに差し替える。その際 `docker-compose.yml` の `--model` と `--served-model-name`、
  および api の `MODEL_NAME` の**3箇所を同じ値に揃えること**。不一致だと vLLM が model not found を返す

## 次のステップ

- 親子チャンク（検索=条文、生成コンテキスト=章全体）
- システムプロンプトに「条件・例外・期限を必ず併記する」を追加。5回とも落ちた4項目はこれで改善する見込み
- 2層目の判定を別系統のモデルに変更（自己採点バイアスの排除）
- 埋め込みを `run_in_executor` へ逃がす（同時アクセス時の直列化を解消）
