#!/usr/bin/env python3
"""
extract_chunks.py

IPAの情報セキュリティガイドライン等、見出し構造のあるPDFをRAG用のJSONチャンクに変換する。

設計方針:
  - pdfplumberでページ単位に単語をフォントサイズ付きで取得
  - 単語をy座標でグルーピングして「行」を再構成
  - 文書全体で最頻出のフォントサイズ（=本文サイズ）を統計的に特定
  - 本文サイズより明確に大きい行、または既知の見出しパターン
    （「第１部」「１ ．．．」「（１）．．．」「取組 1」「No１.」等）に
    一致する短い行を見出しとして扱う
  - ヘッダー・フッター（ページ番号、文書タイトルの繰り返し、縦書きの
    サイドラベル等）はページ間の出現頻度で自動検出して除去する
  - 見出し単位でテキストを束ね、チャンクJSONを出力する

使い方:
  python3 extract_chunks.py input.pdf output.json --source "中小企業の情報セキュリティ対策ガイドライン第4.0版"

出力フォーマット:
  [
    {
      "id": "sme_guideline_v4_0003",
      "section_title": "情報セキュリティ6か条",
      "text": "...",
      "source": "中小企業の情報セキュリティ対策ガイドライン第4.0版",
      "page": 20
    },
    ...
  ]

注意:
  - 見出し検出のしきい値（HEADING_SIZE_RATIO）は文書によって微調整が要る。
    実際のPDFで抽出結果を確認し、見出しが漏れる/拾いすぎる場合は調整すること。
  - 表・図中のテキストはレイアウトが崩れやすいので、抽出結果は目視確認が必須。
"""

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict

import pdfplumber

# ---- 設定値（文書に応じて調整する） -----------------------------------

# 見出し判定: 本文フォントサイズに対する倍率のしきい値
HEADING_SIZE_RATIO = 1.15

# 見出し候補となる行の最大文字数（長すぎる行は見出しではなく本文とみなす）
HEADING_MAX_CHARS = 40

# ヘッダー/フッターとして除去する行の判定: 全ページ数に対する出現率
BOILERPLATE_MIN_PAGE_RATIO = 0.25

# 同一行とみなすy座標の許容誤差（pt）
LINE_Y_TOLERANCE = 2.5

# 既知の見出しパターン（フォントサイズ判定を補強する）
HEADING_PATTERNS = [
    r"^第[０-９0-9１-４]部",
    r"^[０-９0-9]{1,2}[\s　]",  # "１ 経営者の皆様へ" のような大項目
    r"^（[０-９0-9]{1,2}）",     # "（１）認識すべき「３原則」"
    r"^取組[\s　]?[0-9０-９]",
    r"^STEP[\s　]?[0-9０-９]",
    r"^No[０-９0-9]",
    r"^付録[０-９0-9]",
    r"^[①②③④⑤⑥⑦⑧⑨⑩]",
]
HEADING_RE = re.compile("|".join(HEADING_PATTERNS))

PAGE_NUMBER_MARGIN_RATIO = 0.12  # ページ上端/下端からこの比率以内にある数字行のみ候補にする


def upright_only(page):
    """回転（縦書き）文字を除いたページを返す。サイドバーの縦書きタブ index等の混入を防ぐ。"""
    return page.filter(lambda obj: obj.get("object_type") != "char" or obj.get("upright", True))


def extract_printed_page_numbers(pdf):
    """各PDFページについて、ヘッダー/フッター領域にある数字だけの行を印字ページ番号候補として集める。
    戻り値: {pdf_page_index(1始まり): 候補値のリスト}
    """
    candidates = defaultdict(list)
    for page_no, page in enumerate(pdf.pages, start=1):
        height = page.height
        words = upright_only(page).extract_words(extra_attrs=["size"], use_text_flow=False)
        by_line = defaultdict(list)
        for w in words:
            key = round(w["top"] / LINE_Y_TOLERANCE)
            by_line[key].append(w)
        for key, line_words in by_line.items():
            line_words = sorted(line_words, key=lambda w: w["x0"])
            text = "".join(w["text"] for w in line_words).strip()
            if not text.isdigit() or not (1 <= len(text) <= 4):
                continue
            top = line_words[0]["top"]
            if top <= height * PAGE_NUMBER_MARGIN_RATIO or top >= height * (1 - PAGE_NUMBER_MARGIN_RATIO):
                candidates[page_no].append(int(text))
    return candidates


def build_printed_page_map(pdf, n_pages):
    """PDFページ番号 -> 印字ページ番号 のマップを作る。推定できないページはPDFページ番号のまま。"""
    candidates = extract_printed_page_numbers(pdf)
    offsets = Counter()
    for pdf_page, vals in candidates.items():
        for v in vals:
            offsets[v - pdf_page] += 1

    page_map = {p: p for p in range(1, n_pages + 1)}
    if not offsets:
        return page_map, False

    best_offset, support = offsets.most_common(1)[0]
    coverage = support / n_pages
    if coverage < 0.3:
        return page_map, False

    for p in range(1, n_pages + 1):
        vals = candidates.get(p, [])
        matching = [v for v in vals if v - p == best_offset]
        estimated = matching[0] if matching else p + best_offset
        page_map[p] = max(1, estimated)
    return page_map, True


def _point_in_bbox(x, y, bbox):
    x0, top, x1, bottom = bbox
    return x0 <= x <= x1 and top <= y <= bottom


def extract_tables(page):
    """ページ内の表を bbox 付きで抽出する。table.rows から素直に文字列化する。"""
    results = []
    try:
        found = page.find_tables()
    except Exception:
        found = []
    for t in found:
        try:
            data = t.extract()
        except Exception:
            continue
        if not data:
            continue
        results.append({"bbox": t.bbox, "rows": data})
    return results


def table_to_text(rows):
    """表の行データを「列見出し: 値」形式のテキストに変換する（列数不定でもなるべく崩さない）。"""
    rows = [[(c or "").strip().replace("\n", " ") for c in r] for r in rows]
    header = rows[0] if rows else []
    lines = []
    for r in rows[1:]:
        if not any(r):
            continue
        if header and len(header) == len(r):
            parts = [f"{h}:{v}" for h, v in zip(header, r) if v]
            lines.append(" / ".join(parts))
        else:
            lines.append(" / ".join(v for v in r if v))
    return "\n".join(lines)


# 表として抽出したテキストが実は図解・フローチャートなどの誤検出だった場合の
# 簡易な破損判定。しきい値を超えたら検索対象に入れず捨てる。
GARBAGE_MIN_FRAGMENT_CHARS = 4       # これ未満の断片を「短い断片」とみなす
GARBAGE_MAX_SHORT_FRAGMENT_RATIO = 0.5  # 短い断片の比率がこれを超えたら破損とみなす
GARBAGE_DUP_CHAR_PATTERN = re.compile(r"(.)\1")  # 同じ文字が連続（例: ははじじ）


def is_garbage_table_text(text):
    if not text.strip():
        return True
    fragments = re.split(r"[\s/:：]+", text)
    fragments = [f for f in fragments if f]
    if not fragments:
        return True
    short = sum(1 for f in fragments if len(f) < GARBAGE_MIN_FRAGMENT_CHARS)
    if short / len(fragments) > GARBAGE_MAX_SHORT_FRAGMENT_RATIO:
        return True
    # 「ははじじめめにに」のような同一文字の連続重複が多い場合も破損とみなす
    dup_hits = len(GARBAGE_DUP_CHAR_PATTERN.findall(text))
    if dup_hits >= 3:
        return True
    return False


def extract_lines(pdf):
    """全ページから (page_no, y座標, text, max_font_size) の行リストを作る。
    表領域に含まれる単語は除外し、表は別途 table_chunks として抽出する（呼び出し側で結合）。
    """
    all_lines = []
    table_chunks_raw = []
    for page_no, page in enumerate(pdf.pages, start=1):
        tables = extract_tables(upright_only(page))
        table_bboxes = [t["bbox"] for t in tables]
        for t in tables:
            text = table_to_text(t["rows"])
            if not text.strip():
                continue
            is_garbage = is_garbage_table_text(text)
            if is_garbage:
                print(f"[warn] p{page_no}: 破損の疑いがある表を検索対象から除外しました（区切りとしては維持: 先頭 {text[:30]!r}）")
            # 破損していてもテーブルがあった事実（＝周囲のテキストの区切り）は維持する。
            # is_garbage=True のものは build_chunks 側でチャンク化せず、flush の境界としてのみ使う。
            table_chunks_raw.append({"page": page_no, "text": text, "top": t["bbox"][1], "is_garbage": is_garbage})

        words = upright_only(page).extract_words(extra_attrs=["size"], use_text_flow=False)
        words = [
            w for w in words
            if not any(_point_in_bbox((w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2, bbox) for bbox in table_bboxes)
        ]
        if not words:
            continue

        # y座標でグルーピングして行を再構成
        words_sorted = sorted(words, key=lambda w: (round(w["top"] / LINE_Y_TOLERANCE), w["x0"]))
        lines_by_y = defaultdict(list)
        for w in words_sorted:
            key = round(w["top"] / LINE_Y_TOLERANCE)
            lines_by_y[key].append(w)

        for key in sorted(lines_by_y.keys()):
            line_words = sorted(lines_by_y[key], key=lambda w: w["x0"])
            text = "".join(w["text"] for w in line_words)  # 日本語は語間スペース無し想定
            # 単語間に半角スペースが必要な場合(英数字混在)はここで補完
            text = re.sub(r"(?<=[A-Za-z0-9])(?=[A-Za-z0-9])", "", text)
            sizes = [w["size"] for w in line_words]
            max_size = max(sizes) if sizes else 0
            top = line_words[0]["top"]
            all_lines.append(
                {"page": page_no, "top": top, "text": text.strip(), "size": max_size}
            )
    return all_lines, table_chunks_raw


def remove_boilerplate(all_lines, n_pages):
    """複数ページにまたがって繰り返し出現する行（ヘッダー/フッター/縦書きラベル）を除去"""
    text_page_count = defaultdict(set)
    for line in all_lines:
        norm = re.sub(r"\d+", "#", line["text"])  # ページ番号などの数字差異を吸収
        if norm:
            text_page_count[norm].add(line["page"])

    boilerplate_texts = {
        norm
        for norm, pages in text_page_count.items()
        if len(pages) >= max(2, int(n_pages * BOILERPLATE_MIN_PAGE_RATIO))
    }

    filtered = []
    for line in all_lines:
        norm = re.sub(r"\d+", "#", line["text"])
        if norm in boilerplate_texts:
            continue
        # 1〜2文字だけの縦書きサイドラベルの断片（「第」「部」「用」「語」等）も除去
        if len(line["text"]) <= 2 and not line["text"].isdigit():
            continue
        filtered.append(line)
    return filtered


def determine_body_size(lines):
    sizes = [round(l["size"], 1) for l in lines if l["text"]]
    if not sizes:
        return 10.0
    return statistics.mode(sizes)


def is_heading(line, body_size):
    text = line["text"]
    if not text:
        return False
    if len(text) > HEADING_MAX_CHARS:
        return False
    if line["size"] >= body_size * HEADING_SIZE_RATIO:
        return True
    if HEADING_RE.match(text):
        return True
    return False


def build_chunks(lines, table_chunks_raw, body_size, source, doc_id_prefix):
    # 本文の行と表チャンクを (page, top) でマージして時系列順に処理する。
    # 表チャンクは "見出しではない特別な行" として扱い、直前の見出しの下にぶら下げず、
    # 独立したチャンクとして出力する（表の中身と地の文を混ぜない）。
    events = [{"kind": "line", **l} for l in lines]
    events += [{"kind": "table", **t} for t in table_chunks_raw]
    events.sort(key=lambda e: (e["pdf_page"], e["top"]))

    chunks = []
    current_title = "（本文冒頭）"
    current_start_page = events[0]["page"] if events else 1
    buf = []

    def flush():
        text = "\n".join(buf).strip()
        if text:
            chunks.append(
                {
                    "id": f"{doc_id_prefix}_{len(chunks) + 1:04d}",
                    "section_title": current_title,
                    "text": text,
                    "source": source,
                    "page": current_start_page,
                }
            )

    for e in events:
        if e["kind"] == "table":
            flush()
            buf = []
            if not e.get("is_garbage"):
                chunks.append(
                    {
                        "id": f"{doc_id_prefix}_{len(chunks) + 1:04d}",
                        "section_title": f"{current_title}（表）",
                        "text": e["text"],
                        "source": source,
                        "page": e["page"],
                    }
                )
            current_start_page = e["page"]
            continue
        if is_heading(e, body_size):
            flush()
            current_title = e["text"]
            current_start_page = e["page"]
            buf = []
        else:
            buf.append(e["text"])
    flush()
    return chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_pdf")
    ap.add_argument("output_json")
    ap.add_argument("--source", required=True, help="出典として記録する文書名")
    ap.add_argument("--id-prefix", default=None, help="チャンクIDの接頭辞（省略時は出力ファイル名から自動生成）")
    args = ap.parse_args()

    id_prefix = args.id_prefix or re.sub(r"[^a-zA-Z0-9]+", "_", args.output_json.rsplit(".", 1)[0]).strip("_")

    with pdfplumber.open(args.input_pdf) as pdf:
        n_pages = len(pdf.pages)
        print(f"[info] {n_pages} ページを読み込み中...")
        page_map, mapped = build_printed_page_map(pdf, n_pages)
        if mapped:
            print("[info] 印字ページ番号を検出し、PDFページ番号とのオフセットを推定しました")
        else:
            print("[info] 印字ページ番号を推定できなかったため、PDFの内部ページ番号をそのまま使います")
        all_lines, table_chunks_raw = extract_lines(pdf)

    for l in all_lines:
        l["pdf_page"] = l["page"]
        l["page"] = page_map[l["page"]]
    for t in table_chunks_raw:
        t["pdf_page"] = t["page"]
        t["page"] = page_map[t["page"]]

    print(f"[info] 抽出した行数: {len(all_lines)} / 検出した表: {len(table_chunks_raw)}")
    all_lines = remove_boilerplate(all_lines, n_pages)
    print(f"[info] ヘッダー/フッター除去後: {len(all_lines)}")

    body_size = determine_body_size(all_lines)
    print(f"[info] 本文フォントサイズ（推定）: {body_size}")

    chunks = build_chunks(all_lines, table_chunks_raw, body_size, args.source, id_prefix)
    print(f"[info] 生成チャンク数: {len(chunks)}")

    heading_sizes = Counter(round(l["size"], 1) for l in all_lines if is_heading(l, body_size))
    print(f"[info] 見出しとして検出されたフォントサイズ分布: {dict(heading_sizes)}")

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"[done] {args.output_json} に書き出しました")


if __name__ == "__main__":
    main()