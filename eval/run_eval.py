"""固定長 vs 条文分割の比較評価。ホスト側で実行する。

  python eval/run_eval.py                  # 両戦略
  python eval/run_eval.py --strategy fixed

依存: pip install httpx（標準ライブラリ+httpxのみ）
"""
import argparse
import json
import pathlib
import time

import httpx

API = "http://localhost:8080/ask"
QUESTIONS = pathlib.Path(__file__).parent / "questions.json"


def judge(answer: str, keywords: list[str]) -> tuple[bool, list[str]]:
    """全期待キーワードが回答に含まれるか（カンマ数値は桁区切り無視で比較）。"""
    normalized = answer.replace(",", "").replace("，", "")
    missing = []
    for kw in keywords:
        k = kw.replace(",", "")
        if k not in normalized:
            missing.append(kw)
    return len(missing) == 0, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["fixed", "article", "all"], default="all")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()
    strategies = ["fixed", "article"] if args.strategy == "all" else [args.strategy]

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    results = {}

    for strategy in strategies:
        print(f"\n{'='*60}\n戦略: {strategy}\n{'='*60}")
        rows = []
        for q in questions:
            t0 = time.time()
            r = httpx.post(
                API,
                json={"question": q["question"], "strategy": strategy, "top_k": args.top_k},
                timeout=180,
            )
            r.raise_for_status()
            body = r.json()
            elapsed = time.time() - t0
            ok, missing = judge(body["answer"], q["expect_keywords"])

            mark = "○" if ok else "×"
            print(f"\n[{mark}] Q{q['id']}: {q['question']}")
            if not ok:
                print(f"    不足キーワード: {missing}")
            print(f"    出典: {[s['label'] for s in body['sources'][:3]]}")
            print(f"    {elapsed:.1f}s / tokens: {body.get('usage', {})}")

            rows.append(
                {
                    "id": q["id"],
                    "ok": ok,
                    "missing": missing,
                    "elapsed_sec": round(elapsed, 2),
                    "answer": body["answer"],
                    "sources": body["sources"],
                }
            )
        score = sum(1 for r_ in rows if r_["ok"])
        print(f"\n>>> {strategy}: {score}/{len(rows)} 正答")
        results[strategy] = {"score": score, "total": len(rows), "rows": rows}

    out = pathlib.Path(__file__).parent / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n詳細を {out} に保存（記事の素材用）")

    if len(results) == 2:
        print("\n===== サマリ =====")
        for s, r_ in results.items():
            print(f"{s:8s}: {r_['score']}/{r_['total']}")


if __name__ == "__main__":
    main()
