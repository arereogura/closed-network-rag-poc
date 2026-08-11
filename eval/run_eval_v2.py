"""3層評価。旧 run_eval.py のキーワード一致判定を置き換える。

  1層目: 検索の評価（Recall@k）— 根拠となる単位が top_k に入ったか。LLMを介さないので決定的
  2層目: 生成の評価 — 「回答に含まれているべき事実」ごとに別LLMで yes/no 判定
  3層目: 評価セット自身の検査 — anchor が根拠単位の本文に実在するか

旧版は「期待キーワードが回答文字列に含まれるか」だけを見ていたため、
(a) 検索の失敗と生成の失敗が区別できず、
(b) 根拠に存在しない語を期待キーワードに書いても気づけなかった。
3層目は (b) を機械的に潰す。文書全体ではなく「その問題の根拠単位」を対象にするのが要点。

コーパスは2つ。「根拠単位」の粒度だけが違い、3層の構造は共通。

  naiki : 社内規程（data/*.md）。根拠単位 = 条文（第N条）。戦略 fixed / article
  sme   : 中小企業の情報セキュリティ対策ガイドライン第4.0版
          （data/sme_guideline.json）。根拠単位 = 抽出済みチャンク。戦略 fixed / section

実行:
  python3 eval/run_eval_v2.py                       # naiki 両戦略（従来と同じ）
  python3 eval/run_eval_v2.py --corpus sme
  python3 eval/run_eval_v2.py --corpus all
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
OUTDIR = HERE / "results"

sys.path.insert(0, str(ROOT / "api"))
from chunking import load_guideline_units, normalize_for_match  # noqa: E402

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


# --- コーパス定義 ---------------------------------------------------------


def load_naiki_units() -> dict:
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


def load_sme_units() -> dict:
    """抽出済みJSONのチャンクをそのまま検査単位にする。

    ingest が投入するのと同一の文字列（見出し + 本文）を返すこと。
    api/chunking.py に実装があるので import して共有する。
    """
    return load_guideline_units(str(ROOT / "data" / "sme_guideline.json"))


CORPORA = {
    "naiki": {
        "questions": HERE / "questions_v2.json",
        "strategies": ["fixed", "article"],
        "load_units": load_naiki_units,
        "unit_key": lambda g: (g["doc"], g["article"]),
        "unit_name": lambda g: f"{g['doc']} {g['article']}",
        "gold_label": lambda g: g["article"],
        # 人手で書いた綺麗なテキストなので正規化しない（従来の判定と完全に同一）
        "normalize": lambda s: s,
        "outfile": lambda st: f"v2_{st}.json",
    },
    "sme": {
        "questions": HERE / "questions_sme.json",
        "strategies": ["fixed", "section"],
        "load_units": load_sme_units,
        "unit_key": lambda g: g["chunk"],
        "unit_name": lambda g: g["chunk"],
        "gold_label": lambda g: g["chunk"],
        # PDF抽出テキストは紙面の行折り返しが改行として残るため、照合前に正規化する
        "normalize": normalize_for_match,
        "outfile": lambda st: f"v2_sme_{st}.json",
    },
}


# --- 各層 -----------------------------------------------------------------


def layer3_inspect(questions: list, units: dict, spec: dict) -> list:
    """3層目: anchor / probe が根拠単位の本文に実在するかを検査する。"""
    norm = spec["normalize"]
    violations = []
    for q in questions:
        if q["no_answer"]:
            continue  # 「記載なし」を期待する問題は検査対象外
        bodies = []
        for g in q["gold"]:
            key = spec["unit_key"](g)
            if key not in units:
                violations.append(f"Q{q['id']}: 根拠 {spec['unit_name'](g)} が文書内に存在しない")
                continue
            body = units[key]
            bodies.append(body)
            if norm(g["probe"]) not in norm(body):
                violations.append(
                    f"Q{q['id']}: probe「{g['probe']}」が {spec['unit_name'](g)} の本文に無い"
                )
        joined = norm("\n".join(bodies))
        for f in q["facts"]:
            if f["anchor"] and norm(f["anchor"]) not in joined:
                violations.append(
                    f"Q{q['id']}/{f['id']}: anchor「{f['anchor']}」が根拠の本文に無い"
                    f"（根拠: {', '.join(spec['gold_label'](g) for g in q['gold'])}）"
                )
    return violations


def layer1_recall(client: httpx.Client, q: dict, corpus: str, strategy: str,
                  top_k: int, spec: dict, retrieval: dict) -> dict:
    """1層目: 根拠単位の本文が top_k のチャンクに含まれるか。"""
    norm = spec["normalize"]
    r = client.post(
        f"{API}/search",
        json={"question": q["question"], "corpus": corpus, "strategy": strategy,
              "top_k": top_k, **retrieval},
        timeout=900,
    )
    r.raise_for_status()
    retrieved = norm("\n".join(h["text"] for h in r.json()["hits"]))
    hit = [spec["gold_label"](g) for g in q["gold"] if norm(g["probe"]) in retrieved]
    miss = [spec["gold_label"](g) for g in q["gold"] if norm(g["probe"]) not in retrieved]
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


def run(corpus: str, strategy: str, questions: list, spec: dict, top_k: int,
        retrieval: dict) -> dict:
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
            recall = layer1_recall(client, q, corpus, strategy, top_k, spec, retrieval)

            r = client.post(
                f"{API}/ask",
                json={"question": q["question"], "corpus": corpus,
                      "strategy": strategy, "top_k": top_k, **retrieval},
                timeout=900,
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

    return {
        "corpus": corpus,
        "strategy": strategy,
        "top_k": top_k,
        "retrieval": retrieval,
        "judge_model": model,
        "judge_system": JUDGE_SYSTEM,
        "rows": rows,
    }


def summarize(result: dict, questions: list) -> None:
    rows = result["rows"]
    qmap = {q["id"]: q for q in questions}

    gold_total = sum(len(qmap[r["id"]]["gold"]) for r in rows)
    gold_hit = sum(len(r["recall"]["hit"]) for r in rows)
    fact_total = sum(len(r["facts"]) for r in rows)
    fact_ok = sum(1 for r in rows for f in r["facts"] if f["verdict"] == "yes")
    perfect = sum(1 for r in rows if all(f["verdict"] == "yes" for f in r["facts"]))

    print(f"\n--- {result['corpus']} / {result['strategy']} ---")
    print(f"1層目 検索 Recall@k : {gold_hit}/{gold_total} 単位 ({gold_hit / gold_total:.0%})")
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
    ap.add_argument("--corpus", choices=[*CORPORA, "all"], default="naiki")
    ap.add_argument("--strategy", choices=["fixed", "article", "section", "all"], default="all")
    ap.add_argument("--top-k", type=int, default=5)
    # 検索手法。すべて既定オフで、省略時は素の密ベクトル検索（公開済みの数値を再現する）
    ap.add_argument("--mmr", type=float, default=0.0, help=">0 で MMR。値は λ")
    ap.add_argument("--expand", type=int, default=0, help="親子チャンク。ヒットの前後N節を連結")
    ap.add_argument("--fetch-k", type=int, default=30, help="MMR/ハイブリッド/リランクの候補数")
    ap.add_argument("--hybrid", action="store_true", help="BM25 と RRF で融合")
    ap.add_argument("--rerank", action="store_true", help="クロスエンコーダで並べ替え")
    ap.add_argument("--tag", default="", help="出力ファイル名の接尾辞。条件を並行保存するとき用")
    args = ap.parse_args()
    corpora = list(CORPORA) if args.corpus == "all" else [args.corpus]
    retrieval = {"mmr": args.mmr, "expand": args.expand, "fetch_k": args.fetch_k,
                 "hybrid": args.hybrid, "rerank": args.rerank}

    OUTDIR.mkdir(exist_ok=True)
    for corpus in corpora:
        spec = CORPORA[corpus]
        strategies = (
            spec["strategies"]
            if args.strategy == "all"
            else [s for s in spec["strategies"] if s == args.strategy]
        )
        if not strategies:
            print(f"[{corpus}] 戦略 {args.strategy} を持たないのでスキップ")
            continue

        questions = json.loads(spec["questions"].read_text(encoding="utf-8"))
        units = spec["load_units"]()

        print(f"=== [{corpus}] 3層目: 評価セット自身の検査 ===")
        violations = layer3_inspect(questions, units, spec)
        if violations:
            print(f"評価セットに {len(violations)} 件の不整合があります。修正するまで結果は信用できません。")
            for v in violations:
                print(f"  - {v}")
            sys.exit(1)
        print(f"OK: {len(questions)}問の anchor / probe はすべて根拠の本文に実在します\n")

        for strategy in strategies:
            print(f"=== [{corpus}] {strategy} ===")
            result = run(corpus, strategy, questions, spec, args.top_k, retrieval)
            summarize(result, questions)
            name = spec["outfile"](strategy)
            if args.tag:
                name = name.replace(".json", f"_{args.tag}.json")
            out = OUTDIR / name
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"保存: {out}\n")


if __name__ == "__main__":
    main()
