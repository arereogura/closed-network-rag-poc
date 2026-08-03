"""記事用の実測スクリプト。LAN経由の応答時間と同時アクセス劣化を測る。"""
import asyncio
import json
import statistics
import sys
import time

import httpx

API = "http://localhost:8080/ask"
Q = "経費精算の提出期限は？"


def single(n=5):
    """単発リクエストをn回。中央値を採る。"""
    rows = []
    for _ in range(n):
        t0 = time.time()
        r = httpx.post(API, json={"question": Q, "strategy": "article", "top_k": 5}, timeout=180)
        r.raise_for_status()
        b = r.json()
        rows.append(
            {
                "total": time.time() - t0,
                "search": b["timing"]["search_sec"],
                "api_total": b["timing"]["total_sec"],
                "in_tok": b["usage"].get("prompt_tokens"),
                "out_tok": b["usage"].get("completion_tokens"),
            }
        )
    return rows


async def concurrent(n):
    """n件を同時発射し、各リクエストの所要時間を返す。"""
    async with httpx.AsyncClient(timeout=300) as c:
        async def one():
            t0 = time.time()
            r = await c.post(API, json={"question": Q, "strategy": "article", "top_k": 5})
            r.raise_for_status()
            return time.time() - t0

        t0 = time.time()
        times = await asyncio.gather(*[one() for _ in range(n)])
        return {"n": n, "each": times, "avg": statistics.mean(times), "wall": time.time() - t0}


def main():
    out = {}
    print("== 単発 5回 ==", flush=True)
    rows = single(5)
    out["single"] = rows
    for k in ("total", "search", "api_total"):
        vals = [r[k] for r in rows]
        print(f"{k}: median={statistics.median(vals):.2f}s min={min(vals):.2f} max={max(vals):.2f}", flush=True)
    print(f"tokens: in={rows[0]['in_tok']} out={rows[0]['out_tok']}", flush=True)

    print("\n== 同時アクセス ==", flush=True)
    out["concurrent"] = []
    for n in (1, 3, 5):
        r = asyncio.run(concurrent(n))
        out["concurrent"].append(r)
        print(f"同時{n}: 平均{r['avg']:.2f}s 全体{r['wall']:.2f}s 各={[round(t,1) for t in r['each']]}", flush=True)

    json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=2)
    print(f"\nsaved: {sys.argv[1]}", flush=True)


if __name__ == "__main__":
    main()
