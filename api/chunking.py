"""チャンク分割戦略。

fixed:   固定長分割（ベースライン）
article: 条文（第○条）単位の構造分割 + メタデータ付与
"""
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


def build_source_label(meta: dict) -> str:
    """回答の出典表示用ラベル。"""
    if meta.get("strategy") == "article":
        bits = [meta.get("doc", "")]
        if meta.get("article"):
            label = meta["article"]
            if meta.get("title"):
                label += f"（{meta['title']}）"
            bits.append(label)
        return " ".join(b for b in bits if b)
    return f"{meta.get('doc', '')} (offset {meta.get('offset', '?')})"
