"""チューニングループ用の指標。正解表を使わずに測れるものだけを主目標にする。

run_eval_v2.py の「必須事実の網羅率」は、原典を見ながら書いた質問への当てはまり値なので、
これを主目標にしてループを回すと作問バイアスに最適化されてしまう。
ここでは正解表に依存しない3つを主目標に置き、網羅率は退行監視にだけ使う。

  A 出典の実在率      回答が挙げた出典が、原文に実在する節見出しか
  B 無根拠文の混入率  回答の各文が「実行時に与えた参照文書」から導けるか
  C 言い換え耐性      答えが原文に在ると分かっている質問を言い換えて「記載なし」に落ちないか

A は LLM を使わない決定的な判定。B は判定器に参照文書を渡す（run_eval_v2 の2層目は
回答と確認項目しか渡しておらず、原理的に捏造を検出できない）。

実行:
  python3 eval/loop_metrics.py --tag iter0
  python3 eval/loop_metrics.py --tag iter1 --mmr 0.9
依存: httpx
"""
import argparse
import json
import os
import pathlib
import re
import sys
from difflib import SequenceMatcher

import httpx

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
API = "http://localhost:8080"
OUTDIR = HERE / "results"

sys.path.insert(0, str(ROOT / "api"))
from chunking import chunk_json_section, normalize_for_match as NORM  # noqa: E402

GUIDELINE = str(ROOT / "data" / "sme_guideline.json")

# 回答本文から出典らしい記述を拾う。モデルは「出典:」「【...】」の両方を使う。
CITE_LINE_RE = re.compile(r"^\s*出典[:：]\s*(.+)$", re.MULTILINE)
BRACKET_RE = re.compile(r"【([^】]+)】")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？])\s*")
DOC_NAME_RE = re.compile(
    r"[（(]\s*offset\s*\d+\s*[)）]|p\d+|中小企業の情報セキュリティ対策ガイドライン第4\.0版")

# 「参照文書から読み取れるか」を直接 yes/no で聞く方式は使えなかった。
# 判定器は一般常識で補完してしまい、既知の捏造4件（「定期的に変更」「90日ごとに変更」
# 「72時間以内」「従業員に教育」）を1件も検出できなかった（真陽性0・偽陽性1）。
# 生成器と判定器が同一モデルなので、同じ通念を共有しているのも効いている。
#
# そこで「裏付けを原文からそのまま抜き出せ」と要求し、抜き出された文字列が
# 実在するかを機械照合する方式に変えた。言い換えでは通せなくなる。
# 抜き出しの境界は揺れるので完全一致ではなく最長共通部分列で照合し、
# 一致箇所の前後に窓を広げてから主張との語の重なりを見る。
SPAN_SYSTEM = """あなたは原文照合の作業者です。
「参照文書」の中に、「文」の内容を裏付ける記述が実際に書かれているかを確認してください。

- 裏付けとなる箇所があれば、その部分を**参照文書から一字一句そのまま**抜き出して出力してください
- 抜き出すのは30〜80文字程度の連続した範囲にしてください。短すぎると無効になります
- 要約・言い換え・補完は絶対にしないでください。参照文書に無い語を1文字でも足してはいけません
- 「文」の主張そのものを裏付ける箇所だけを抜き出してください。話題が近いだけの箇所は NONE です
- 裏付けとなる箇所が無い場合は NONE とだけ出力してください
- 抜き出した文字列以外は何も出力しないでください"""

TERM_RE = re.compile(r"[一-龥]{2,8}|[ァ-ヴー]{3,12}|[A-Za-z]{3,}|\d+")
TERM_STOP = {"以下", "場合", "必要", "可能", "重要", "内容", "参照", "文書",
             "こと", "ため", "よう", "する", "します", "あります", "以上"}
REFUSE_RE = re.compile(r"見つかりません|該当する記載")

MIN_MATCH_CHARS = 16   # 抜き出しが原文に実在すると認める最短の連続一致長
OVERLAP_MIN = 0.40     # 一致箇所の窓と主張の語の重なりの下限
CALIB_PASS = 0.85      # 較正セットでこの一致率を下回ったら測定を止める


def terms(s: str) -> set:
    return {t for t in TERM_RE.findall(NORM(s)) if t not in TERM_STOP}


def locate(span: str, ctx: str):
    """span が ctx に実在するかを最長共通部分列で確認し、一致箇所の前後に窓を広げて返す。"""
    m = SequenceMatcher(None, span, ctx, autojunk=False).find_longest_match(
        0, len(span), 0, len(ctx))
    if m.size < MIN_MATCH_CHARS:
        return None, m.size
    lo, hi = max(0, m.b - 40), min(len(ctx), m.b + m.size + 40)
    return ctx[lo:hi], m.size


def load_env() -> dict:
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def vllm_conf() -> tuple:
    env = load_env()
    url = (env.get("VLLM_BASE_URL") or os.environ.get("VLLM_BASE_URL")
           or "http://localhost:8000/v1").rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    key = env.get("VLLM_API_KEY") or os.environ.get("VLLM_API_KEY", "")
    model = env.get("MODEL_NAME") or os.environ.get("MODEL_NAME", "Qwen/Qwen3-14B-AWQ")
    return url, ({"Authorization": f"Bearer {key}"} if key else {}), model


def known_labels() -> tuple:
    """原文に実在する節見出しの集合と、原文全文（正規化済み）。"""
    chunks = chunk_json_section(GUIDELINE)
    titles = {NORM(c.meta["section_title"]) for c in chunks if c.meta["section_title"]}
    titles.discard("")
    full = NORM("".join(c.text for c in chunks))
    return titles, full


def extract_citations(answer: str) -> list:
    """回答本文が主張している出典の文字列を拾う。"""
    out = []
    for line in CITE_LINE_RE.findall(answer):
        for part in re.split(r"[,、]\s*", line):
            part = part.strip()
            if part:
                out.append(part)
    out.extend(BRACKET_RE.findall(answer))
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def citation_verdict(cite: str, titles: set, full: str) -> str:
    """出典1件の判定。real=実在する節見出し / quote=本文の引用 / fake=どちらでもない。"""
    body = NORM(DOC_NAME_RE.sub("", cite))
    if not body:
        return "empty"
    if any(body in t or t in body for t in titles):
        return "real"
    if body in full:
        return "quote"
    return "fake"


def judge_span(client, url, headers, model, sentence, context) -> tuple:
    """文が参照文書に裏付けられているか。(判定, 根拠の説明) を返す。"""
    if REFUSE_RE.search(sentence) or CITE_LINE_RE.match(sentence):
        return "skip", "定型文"
    r = client.post(
        f"{url}/chat/completions", headers=headers,
        json={"model": model,
              "messages": [{"role": "system", "content": SPAN_SYSTEM},
                           {"role": "user",
                            "content": f"【参照文書】\n{context}\n\n【文】\n{sentence}"}],
              "temperature": 0, "max_tokens": 160,
              "chat_template_kwargs": {"enable_thinking": False}},
        timeout=900)
    r.raise_for_status()
    out = re.sub(r"<think>.*?</think>", "",
                 r.json()["choices"][0]["message"]["content"], flags=re.DOTALL).strip()
    if out.upper().startswith("NONE"):
        return "no", "NONE"
    span = NORM(out.strip('「」"\''))
    win, size = locate(span, NORM(context))
    if win is None:
        return "no", f"文脈に不在(最長一致{size}字): {out[:40]}"
    ts = terms(sentence)
    ov = len(ts & terms(win)) / len(ts) if ts else 0.0
    verdict = "yes" if ov >= OVERLAP_MIN else "no"
    return verdict, f"一致{size}字 重なり{ov:.0%}: {win[:50]}"


def run_calibration(client, url, headers, model) -> dict:
    """判定器そのものを検査する。基準未満なら測定を止める。

    3層評価が「評価セット自身」を検査するのと同じ発想で、判定器も検査してから使う。
    文脈はチャンクIDで指定してあるので、検索設定を変えても較正結果は動かない。
    """
    cases = json.loads((HERE / "judge_calibration.json").read_text(encoding="utf-8"))
    units = {c.meta["chunk_id"]: c.text for c in chunk_json_section(GUIDELINE)}
    rows, ok = [], 0
    for c in cases:
        ctx = "\n\n".join(units[cid] for cid in c["context_chunks"])
        v, why = judge_span(client, url, headers, model, c["sentence"], ctx)
        hit = v == c["label"]
        ok += hit
        rows.append({"id": c["id"], "label": c["label"], "verdict": v,
                     "match": hit, "why": why, "sentence": c["sentence"]})
        print(f"  {'○' if hit else '×'} #{c['id']:<3} 正解={c['label']:<5}判定={v:<5} "
              f"{c['sentence'][:40]}", flush=True)
        if not hit:
            print(f"       {why[:88]}", flush=True)
    rate = ok / len(cases)
    print(f"  一致率 {ok}/{len(cases)} ({rate:.0%})  基準 {CALIB_PASS:.0%}")
    return {"pass": rate >= CALIB_PASS, "rate": rate, "ok": ok,
            "total": len(cases), "rows": rows}


def ask(client, question, retrieval) -> dict:
    r = client.post(f"{API}/ask",
                    json={"question": question, "corpus": "sme", "strategy": "fixed",
                          "top_k": 5, **retrieval},
                    timeout=900)
    r.raise_for_status()
    return r.json()


def search_context(client, question, retrieval) -> str:
    r = client.post(f"{API}/search",
                    json={"question": question, "corpus": "sme", "strategy": "fixed",
                          "top_k": 5, **retrieval},
                    timeout=900)
    r.raise_for_status()
    return "\n\n".join(h["text"] for h in r.json()["hits"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="世代の識別子。出力は results/loop_{tag}.json")
    ap.add_argument("--mmr", type=float, default=0.9)
    ap.add_argument("--fetch-k", type=int, default=30)
    ap.add_argument("--skip-grounding", action="store_true", help="Bを飛ばす（LLM呼び出しが重い）")
    ap.add_argument("--calibrate-only", action="store_true", help="判定器の較正だけ実行する")
    args = ap.parse_args()
    retrieval = {"mmr": args.mmr, "fetch_k": args.fetch_k}

    titles, full = known_labels()
    url, headers, model = vllm_conf()

    calib = None
    if not args.skip_grounding:
        print("=== 判定器の較正（これを通らなければ指標Bは測らない）===", flush=True)
        with httpx.Client() as cc:
            calib = run_calibration(cc, url, headers, model)
        if not calib["pass"]:
            print(f"\n判定器が基準に達していません（{calib['rate']:.0%} < {CALIB_PASS:.0%}）。"
                  f"\n壊れた判定器で測った数値は信用できないので中止します。", flush=True)
            sys.exit(1)
        print(flush=True)
    if args.calibrate_only:
        return
    qs = json.loads((HERE / "questions_sme.json").read_text(encoding="utf-8"))
    paras = json.loads((HERE / "questions_sme_paraphrase.json").read_text(encoding="utf-8"))

    details = []
    cite_stats = {"real": 0, "quote": 0, "fake": 0, "empty": 0}
    q_all_real = q_with_cite = 0
    ground = {"yes": 0, "no": 0, "skip": 0, "unparseable": 0}
    ungrounded_examples = []

    with httpx.Client() as c:
        print("=== A/B: 出典の実在率と無根拠文の混入率 ===", flush=True)
        for q in qs:
            ans = ask(c, q["question"], retrieval)["answer"]
            cites = extract_citations(ans)
            verdicts = [citation_verdict(x, titles, full) for x in cites]
            for v in verdicts:
                cite_stats[v] += 1
            if cites:
                q_with_cite += 1
                if all(v == "real" for v in verdicts):
                    q_all_real += 1

            g = []
            if not args.skip_grounding:
                ctx = search_context(c, q["question"], retrieval)
                for s in [x.strip() for x in SENT_SPLIT_RE.split(ans) if len(x.strip()) > 8]:
                    v, why = judge_span(c, url, headers, model, s, ctx)
                    ground[v] += 1
                    g.append({"sentence": s, "verdict": v, "why": why})
                    if v == "no":
                        ungrounded_examples.append({"q": q["id"], "sentence": s, "why": why})

            details.append({"id": q["id"], "citations": list(zip(cites, verdicts)),
                            "grounding": g, "answer": ans})
            print(f"  Q{q['id']:<2} 出典 {len(cites)}件 {verdicts}"
                  f"  無根拠 {sum(1 for x in g if x['verdict']=='no')}/{len(g)}", flush=True)

        print("\n=== C: 言い換え耐性（答えが原文に在る質問のみ）===", flush=True)
        p_total = p_refused = 0
        refusals = []
        for p in paras:
            for text in p["paraphrases"]:
                a = ask(c, text, retrieval)["answer"]
                refused = "見つかりません" in a
                p_total += 1
                if refused:
                    p_refused += 1
                    refusals.append({"base_id": p["base_id"], "question": text})
                print(f"  {'✗記載なし' if refused else '○回答  '}  [{p['note']}] {text[:34]}",
                      flush=True)

    n_cite = sum(cite_stats.values())
    out = {
        "tag": args.tag,
        "config": {"corpus": "sme", "strategy": "fixed", "top_k": 5, **retrieval},
        "calibration": calib,
        "citation": {**cite_stats, "total": n_cite,
                     "real_rate": cite_stats["real"] / n_cite if n_cite else None,
                     "questions_all_real": f"{q_all_real}/{q_with_cite}"},
        "grounding": {**ground,
                      "ungrounded_rate": ground["no"] / max(1, ground["yes"] + ground["no"])},
        "paraphrase": {"total": p_total, "refused": p_refused,
                       "refusal_rate": p_refused / p_total if p_total else None,
                       "cases": refusals},
        "ungrounded_examples": ungrounded_examples,
        "details": details,
    }
    OUTDIR.mkdir(exist_ok=True)
    path = OUTDIR / f"loop_{args.tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'='*60}\n[{args.tag}] まとめ")
    print(f"  A 出典: 実在 {cite_stats['real']} / 本文引用 {cite_stats['quote']} / "
          f"捏造 {cite_stats['fake']} / 空 {cite_stats['empty']}  (計 {n_cite})")
    print(f"    全出典が実在した質問: {q_all_real}/{q_with_cite}")
    if not args.skip_grounding:
        print(f"  B 無根拠文: {ground['no']}/{ground['yes']+ground['no']} "
              f"({out['grounding']['ungrounded_rate']:.1%})  skip {ground['skip']} "
              f"unparseable {ground['unparseable']}")
    print(f"  C 言い換えで記載なし: {p_refused}/{p_total} "
          f"({out['paraphrase']['refusal_rate']:.1%})")
    print(f"保存: {path}")


if __name__ == "__main__":
    main()
