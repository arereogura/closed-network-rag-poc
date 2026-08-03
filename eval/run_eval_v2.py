"""3層評価。旧 run_eval.py のキーワード一致判定を置き換える。

  1層目: 検索の評価（Recall@k）— 根拠条文が top_k に入ったか。LLMを介さないので決定的
  2層目: 生成の評価 — 「回答に含まれているべき事実」ごとに別LLMで yes/no 判定
  3層目: 評価セット自身の検査 — anchor が根拠条文の本文に実在するか

旧版は「期待キーワードが回答文字列に含まれるか」だけを見ていたため、
(a) 検索の失敗と生成の失敗が区別できず、
(b) 根拠条文に存在しない語を期待キーワードに書いても気づけなかった。
3層目は (b) を機械的に潰す。文書全体ではなく「その問題の根拠条文」を対象にするのが要点。

実行:
  python3 eval/run_eval_v2.py                  # 両戦略
  python3 eval/run_eval_v2.py --strategy article
依存: httpx
"""
import argparse
import json
import os
import pathlib
import re
import sys

import httpx

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
API = "http://localhost:8080"
QUESTIONS = HERE / "questions_v2.json"
OUTDIR = HERE / "results"

JUDGE_SYSTEM = """あなたは回答の採点者です。
与えられた「回答」に「確認項目」の内容が述べられているかだけを判定してください。
- 表現の違い・言い換えは問いません。意味として述べられていれば yes です
- 述べられていない場合、または誤った内容を述べている場合は no です
- yes か no のみを出力してください。理由は書かないでください"""


def load_env() -> dict:
    """.env を読む（python-dotenv を足さないための最小実装）。"""
    env = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def normalize_vllm_url(url: str) -> str:
    url = url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


def load_articles() -> dict:
    """data/*.md を「第N条」単位に割る。3層目の検査対象。

    戻り値: {(文書名, "第13条"): 条文本文}
    """
    out = {}
    pattern = re.compile(r"^(第\d+条)[（(]", re.MULTILINE)
    for path in sorted((ROOT / "data").glob("*.md")):
        doc = path.stem
        text = path.read_text(encoding="utf-8")
        marks = list(pattern.finditer(text))
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            out[(doc, m.group(1))] = text[m.start():end].strip()
    return out


def layer3_inspect(questions: list, articles: dict) -> list:
    """3層目: anchor / probe が根拠条文の本文に実在するかを検査する。"""
    violations = []
    for q in questions:
        if q["no_answer"]:
            continue  # 「記載なし」を期待する問題は検査対象外
        bodies = []
        for g in q["gold"]:
            key = (g["doc"], g["article"])
            if key not in articles:
                violations.append(f"Q{q['id']}: 根拠条文 {g['doc']} {g['article']} が文書内に存在しない")
                continue
            body = articles[key]
            bodies.append(body)
            if g["probe"] not in body:
                violations.append(
                    f"Q{q['id']}: probe「{g['probe']}」が {g['doc']} {g['article']} の本文に無い"
                )
        joined = "\n".join(bodies)
        for f in q["facts"]:
            if f["anchor"] and f["anchor"] not in joined:
                violations.append(
                    f"Q{q['id']}/{f['id']}: anchor「{f['anchor']}」が根拠条文の本文に無い"
                    f"（根拠条文: {', '.join(g['article'] for g in q['gold'])}）"
                )
    return violations


def layer1_recall(client: httpx.Client, q: dict, strategy: str, top_k: int) -> dict:
    """1層目: 根拠条文の本文が top_k のチャンクに含まれるか。"""
    r = client.post(
        f"{API}/search",
        json={"question": q["question"], "strategy": strategy, "top_k": top_k},
        timeout=120,
    )
    r.raise_for_status()
    retrieved = "\n".join(h["text"] for h in r.json()["hits"])
    hit = [g["article"] for g in q["gold"] if g["probe"] in retrieved]
    miss = [g["article"] for g in q["gold"] if g["probe"] not in retrieved]
    return {"hit": hit, "miss": miss}


def layer2_judge(client: httpx.Client, vllm: str, headers: dict, model: str,
                 answer: str, fact: dict) -> str:
    """2層目: 事実1件が回答に述べられているかを別LLMに yes/no で判定させる。"""
    r = client.post(
        f"{vllm}/chat/completions",
        headers=headers,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": f"【回答】\n{answer}\n\n【確認項目】\n{fact['statement']}"},
            ],
            "temperature": 0,
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=120,
    )
    r.raise_for_status()
    verdict = r.json()["choices"][0]["message"]["content"].strip().lower()
    return "yes" if verdict.startswith("y") else "no"


def run(strategy: str, questions: list, articles: dict, top_k: int) -> dict:
    env = load_env()
    vllm = normalize_vllm_url(
        env.get("VLLM_BASE_URL") or os.environ.get("VLLM_BASE_URL") or "http://localhost:8000/v1"
    )
    key = env.get("VLLM_API_KEY") or os.environ.get("VLLM_API_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    model = env.get("MODEL_NAME") or os.environ.get("MODEL_NAME", "Qwen/Qwen3-14B-AWQ")

    rows = []
    with httpx.Client() as client:
        for q in questions:
            recall = layer1_recall(client, q, strategy, top_k)

            r = client.post(
                f"{API}/ask",
                json={"question": q["question"], "strategy": strategy, "top_k": top_k},
                timeout=300,
            )
            r.raise_for_status()
            answer = r.json()["answer"]

            facts = [
                {"id": f["id"], "verdict": layer2_judge(client, vllm, headers, model, answer, f)}
                for f in q["facts"]
            ]

            rows.append({"id": q["id"], "recall": recall, "facts": facts, "answer": answer})

            ok_facts = sum(1 for f in facts if f["verdict"] == "yes")
            rec = "—" if not q["gold"] else f"{len(recall['hit'])}/{len(q['gold'])}"
            missing = ",".join(f["id"] for f in facts if f["verdict"] == "no")
            print(
                f"Q{q['id']:<2} 検索 {rec:>5}  生成 {ok_facts}/{len(facts)}"
                f"  {'欠落: ' + missing if missing else ''}",
                flush=True,
            )

    return {"strategy": strategy, "judge_model": model, "judge_system": JUDGE_SYSTEM, "rows": rows}


def summarize(result: dict, questions: list) -> None:
    rows = result["rows"]
    qmap = {q["id"]: q for q in questions}

    gold_total = sum(len(qmap[r["id"]]["gold"]) for r in rows)
    gold_hit = sum(len(r["recall"]["hit"]) for r in rows)
    fact_total = sum(len(r["facts"]) for r in rows)
    fact_ok = sum(1 for r in rows for f in r["facts"] if f["verdict"] == "yes")
    perfect = sum(1 for r in rows if all(f["verdict"] == "yes" for f in r["facts"]))

    print(f"\n--- {result['strategy']} ---")
    print(f"1層目 検索 Recall@k : {gold_hit}/{gold_total} 条文 ({gold_hit / gold_total:.0%})")
    print(f"2層目 生成 必須事実  : {fact_ok}/{fact_total} 項目 ({fact_ok / fact_total:.0%})")
    print(f"        全項目充足の質問: {perfect}/{len(rows)}")

    broken = [r["id"] for r in rows if r["recall"]["miss"]]
    gen_only = [
        r["id"] for r in rows
        if not r["recall"]["miss"] and any(f["verdict"] == "no" for f in r["facts"])
    ]
    if broken:
        print(f"  検索で落ちた質問  : {broken}")
    if gen_only:
        print(f"  検索○・生成×の質問: {gen_only}  ← 旧版では検索失敗と区別できなかった")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["fixed", "article", "all"], default="all")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()
    strategies = ["fixed", "article"] if args.strategy == "all" else [args.strategy]

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    articles = load_articles()

    print("=== 3層目: 評価セット自身の検査 ===")
    violations = layer3_inspect(questions, articles)
    if violations:
        print(f"評価セットに {len(violations)} 件の不整合があります。修正するまで結果は信用できません。")
        for v in violations:
            print(f"  - {v}")
        sys.exit(1)
    print(f"OK: {len(questions)}問の anchor / probe はすべて根拠条文の本文に実在します\n")

    OUTDIR.mkdir(exist_ok=True)
    for strategy in strategies:
        print(f"=== {strategy} ===")
        result = run(strategy, questions, articles, args.top_k)
        summarize(result, questions)
        out = OUTDIR / f"v2_{strategy}.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"保存: {out}\n")


if __name__ == "__main__":
    main()
