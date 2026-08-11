"""チャンク分割戦略。

fixed:   固定長分割（ベースライン）
article: 条文（第○条）単位の構造分割 + メタデータ付与（社内規程コーパス）
section: PDFから抽出済みの節単位JSONをそのまま使う（ガイドラインコーパス）
"""
import json
import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    meta: dict = field(default_factory=dict)


def chunk_fixed(text: str, doc_name: str, size: int = 500, overlap: int = 100) -> list[Chunk]:
    """文字数ベースの固定長分割。文脈を無視してぶった切るベースライン。"""
    chunks = []
    step = size - overlap
    for i in range(0, len(text), step):
        piece = text[i : i + size].strip()
        if len(piece) < 50:
            continue
        chunks.append(Chunk(text=piece, meta={"doc": doc_name, "strategy": "fixed", "offset": i}))
    return chunks


ARTICLE_RE = re.compile(r"(?=^第[0-9０-９一二三四五六七八九十百]+条)", re.MULTILINE)
CHAPTER_RE = re.compile(r"^(第[0-9０-９一二三四五六七八九十]+章[^\n]*)", re.MULTILINE)
ARTICLE_HEAD_RE = re.compile(r"^(第[0-9０-９一二三四五六七八九十百]+条)\s*[（(]?([^）)\n]*)[）)]?")


def chunk_article(text: str, doc_name: str, max_len: int = 1200) -> list[Chunk]:
    """条文単位で分割し、文書名・章・条番号・見出しをメタデータに持たせる。

    長すぎる条は max_len で追加分割（条番号メタは維持）。
    条の前にある前文・章見出し部分は個別チャンクとして保持。
    """
    chunks: list[Chunk] = []
    current_chapter = ""

    parts = ARTICLE_RE.split(text)
    for part in parts:
        part = part.strip()
        if not part:
            continue

        # このパート内に章見出しがあれば現在章を更新
        ch = CHAPTER_RE.findall(part)
        if ch:
            current_chapter = ch[-1].strip()

        head = ARTICLE_HEAD_RE.match(part)
        if head:
            article_no = head.group(1)
            title = head.group(2).strip()
            meta = {
                "doc": doc_name,
                "strategy": "article",
                "chapter": current_chapter,
                "article": article_no,
                "title": title,
            }
        else:
            # 前文・章見出しのみのパート
            meta = {
                "doc": doc_name,
                "strategy": "article",
                "chapter": current_chapter,
                "article": "",
                "title": "前文",
            }

        if len(part) <= max_len:
            chunks.append(Chunk(text=part, meta=meta))
        else:
            for i in range(0, len(part), max_len - 100):
                piece = part[i : i + max_len].strip()
                if len(piece) < 50:
                    continue
                m = dict(meta)
                m["part"] = i // (max_len - 100)
                chunks.append(Chunk(text=piece, meta=m))

    return chunks


# --- ガイドラインコーパス（抽出済みJSON）用 ------------------------------
#
# PDFから抽出したテキストは、紙面の行折り返しがそのまま改行として残っている。
#   例: 'パスワードは「長\nく」、「複雑に」、「使い回さない」ようにして'
# さらに両端揃えの詰め物として '…'（三点リーダ）や \x07 が語中に混入する。
# そのため「原文に逐語で存在するか」を素直な部分一致で判定すると、
# 実在する語句でも改行や詰め物をまたいだ瞬間に不一致になる。
# 照合の前に両辺から空白・改行・詰め物を落として正規化する。
# 社内規程コーパス（data/*.md）は人手で書いた綺麗なテキストなので正規化しない。
MATCH_NOISE_RE = re.compile("[\\s\u0007\u00ad\u2026]+")


def normalize_for_match(text: str) -> str:
    """逐語一致の照合用に、改行・空白・抽出時の詰め物を除去する。"""
    return MATCH_NOISE_RE.sub("", text)


def chunk_json_section(path: str) -> list[Chunk]:
    """抽出済みJSONの節をそのまま1チャンクとして読み込む。

    見出しを本文の先頭に付けてから埋め込む。抽出結果には本文が数十文字しかない
    節が多数あり（199件中56件が100文字未満）、本文だけでは何の話か判別できない。
    """
    with open(path, encoding="utf-8") as f:
        records = json.load(f)

    chunks = []
    for r in records:
        title = r.get("section_title", "").strip()
        body = r.get("text", "").strip()
        if not body:
            continue
        chunks.append(
            Chunk(
                text=f"{title}\n{body}" if title else body,
                meta={
                    "doc": r.get("source", ""),
                    "strategy": "section",
                    "chunk_id": r.get("id", ""),
                    "section_title": title,
                    "page": r.get("page", 0),
                    # 文書順の連番。親子チャンク（ヒットの前後を連結する）で使う。
                    # 空本文をスキップするので JSON の添字とは一致させず、採用順で振る。
                    "seq": len(chunks),
                },
            )
        )
    return chunks


def load_guideline_units(path: str) -> dict:
    """評価3層目の検査単位。{チャンクID: 見出し+本文}。

    chunk_json_section が実際に投入する文字列と同一にすること。
    ここがずれると「原文に存在するのに存在しない」と誤検知する。
    """
    return {c.meta["chunk_id"]: c.text for c in chunk_json_section(path)}


def guideline_full_text(path: str) -> str:
    """固定長分割のベースライン用に、抽出済みJSONを1本の文書へ連結する。"""
    return "\n".join(c.text for c in chunk_json_section(path))


def chunk_guideline_fixed(path: str, size: int = 500, overlap: int = 100) -> list[Chunk]:
    """固定長分割。ただし元の節の見出しとページを payload に残す。

    素の chunk_fixed は meta が {doc, strategy, offset} しか無いため、出典として
    「(offset 39200)」しか出せない。利用者が原典で検証する手段が無く、
    プロンプトで「節の見出しを出典に書け」と命じると存在しない情報を求めることになり、
    モデルは本文から見出しらしい行を拾って捏造する（実測で 全出典が実在した質問 3/15）。
    連結時に オフセット→節 の対応を記録しておけば、実在するラベルだけを機械的に付けられる。
    """
    sections = chunk_json_section(path)
    spans, parts, pos = [], [], 0
    for c in sections:
        parts.append(c.text)
        spans.append((pos, pos + len(c.text), c.meta))
        pos += len(c.text) + 1  # 連結時の改行ぶん
    full = "\n".join(parts)

    chunks: list[Chunk] = []
    step = size - overlap
    for i in range(0, len(full), step):
        piece = full[i:i + size].strip()
        if len(piece) < 50:
            continue
        lo, hi = i, i + size
        hit = [m for s, e, m in spans if s < hi and e > lo]
        chunks.append(Chunk(text=piece, meta={
            "doc": sections[0].meta["doc"] if sections else "",
            "strategy": "fixed",
            "offset": i,
            "section_titles": [m["section_title"] for m in hit if m["section_title"]],
            "pages": sorted({m["page"] for m in hit if m.get("page")}),
            "chunk_ids": [m["chunk_id"] for m in hit],
        }))
    return chunks


def build_source_label(meta: dict) -> str:
    """回答の出典表示用ラベル。"""
    if meta.get("strategy") == "section":
        bits = [meta.get("doc", "")]
        if meta.get("page"):
            bits.append(f"p{meta['page']}")
        if meta.get("section_title"):
            bits.append(meta["section_title"])
        return " ".join(b for b in bits if b)
    # 見出し/ページを持つ固定長チャンク（chunk_guideline_fixed）。
    # 出典は必ず「文書名 pN 見出し」の形にし、実在するものしか出さない。
    if meta.get("section_titles"):
        pages = meta.get("pages") or []
        page = f"p{pages[0]}" if len(pages) == 1 else (
            f"p{pages[0]}-{pages[-1]}" if pages else "")
        titles = meta["section_titles"]
        head = titles[0] if len(titles) == 1 else f"{titles[0]} 〜 {titles[-1]}"
        return " ".join(b for b in (meta.get("doc", ""), page, head) if b)
    if meta.get("strategy") == "article":
        bits = [meta.get("doc", "")]
        if meta.get("article"):
            label = meta["article"]
            if meta.get("title"):
                label += f"（{meta['title']}）"
            bits.append(label)
        return " ".join(b for b in bits if b)
    return f"{meta.get('doc', '')} (offset {meta.get('offset', '?')})"
