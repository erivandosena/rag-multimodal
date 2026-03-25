from __future__ import annotations

import re
from typing import Iterable

from rag_livro.config import CHUNK_MAX_CHARS


def join_texts(items: Iterable[str]) -> str:
    return "\n\n".join([item.strip() for item in items if item and item.strip()]).strip()


def clean_text(text: str) -> str:
    text = text or ""
    return re.sub(r"\s+", " ", text).strip()


def text_quality(text: str) -> float:
    text = clean_text(text)
    if not text:
        return -10.0

    total = len(text)
    alpha = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    spaces = sum(ch.isspace() for ch in text)
    punctuation = sum(ch in ".,;:!?()-/[]{}" for ch in text)
    other = total - alpha - digits - spaces - punctuation
    tokens = re.findall(r"[A-Za-zÀ-ÿ0-9]+", text)
    long_tokens = sum(1 for token in tokens if len(token) >= 3)
    alpha_ratio = alpha / max(total, 1)
    other_ratio = other / max(total, 1)

    score = 0.0
    score += min(len(tokens) * 0.2, 4.0)
    score += min(long_tokens * 0.3, 4.0)
    score += alpha_ratio * 3.0
    score -= other_ratio * 5.0

    if len(text) < 20:
        score -= 1.0

    return score


def should_keep_chunk_text(text: str, kind: str) -> bool:
    text = clean_text(text)
    if not text:
        return False

    alpha = sum(ch.isalpha() for ch in text)
    ratio = alpha / max(len(text), 1)
    token_count = len(re.findall(r"[A-Za-zÀ-ÿ0-9]+", text))

    if kind in {"page_summary", "page_title", "document_marker"}:
        return True

    if kind in {"table", "figure"}:
        return len(text) >= 20

    if len(text) < 30:
        return False

    if ratio < 0.5:
        return False

    if token_count < 4 and kind not in {"block_title", "block_subtitle", "note"}:
        return False

    if text_quality(text) < 0.25:
        return False

    return True


def split_long_text(text: str, max_chars: int) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    parts = re.split(r"(?<=[\.\!\?\:;])\s+", text)
    chunks = []
    buffer = ""

    for part in parts:
        part = clean_text(part)
        if not part:
            continue
        candidate = f"{buffer} {part}".strip() if buffer else part
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            if len(part) <= max_chars:
                buffer = part
            else:
                start = 0
                while start < len(part):
                    end = start + max_chars
                    chunks.append(part[start:end].strip())
                    start = end
                buffer = ""

    if buffer:
        chunks.append(buffer)

    return chunks


def append_chunk(
    chunks: list[dict],
    *,
    counter: int,
    page: int,
    kind: str,
    text: str,
    image_path: str,
    page_title: str,
    document_markers: list[str],
    document_labels: list[str],
    page_type: str,
) -> int:
    text = clean_text(text)
    if not text:
        return counter

    chunks.append(
        {
            "chunk_id": f"page_{page:04d}_chunk_{counter:03d}",
            "page": page,
            "kind": kind,
            "text": text,
            "image_path": image_path,
            "page_title": page_title,
            "document_markers": document_markers,
            "document_labels": document_labels,
            "page_type": page_type,
        }
    )
    return counter + 1


def _is_block_chunk_worthy(text: str) -> bool:
    text = clean_text(text)
    if not text:
        return False

    if len(text) < 30:
        return False

    alpha = sum(ch.isalpha() for ch in text)
    ratio = alpha / max(len(text), 1)
    if ratio < 0.5:
        return False

    if text_quality(text) < 0.25:
        return False

    return True


def make_chunks(page_data: dict, max_chars: int | None = None) -> list[dict]:
    max_chars = max_chars or CHUNK_MAX_CHARS

    page = page_data["page"]
    image_path = page_data["image_path"]
    page_title = clean_text(page_data.get("page_title", ""))
    page_summary = clean_text(page_data.get("page_summary", ""))
    document_labels = page_data.get("document_labels", []) or []
    document_markers = page_data.get("document_markers", []) or []
    page_type = clean_text(page_data.get("page_type", ""))
    blocks = page_data.get("blocks", []) or []
    tables = page_data.get("tables", []) or []
    figures = page_data.get("figures", []) or []

    chunks: list[dict] = []
    counter = 1

    summary_parts = [
        f"Título da página: {page_title}" if page_title else "",
        f"Marcadores estruturais: {', '.join(document_markers)}" if document_markers else "",
        f"Tipo da página: {page_type}" if page_type else "",
        f"Resumo da página: {page_summary}" if page_summary else "",
        f"Rótulos extraídos: {', '.join(document_labels)}" if document_labels else "",
    ]

    summary_text = join_texts(summary_parts)
    if should_keep_chunk_text(summary_text, "page_summary"):
        counter = append_chunk(
            chunks,
            counter=counter,
            page=page,
            kind="page_summary",
            text=summary_text,
            image_path=image_path,
            page_title=page_title,
            document_markers=document_markers,
            document_labels=document_labels,
            page_type=page_type,
        )

    if page_title:
        title_text = f"Título da página: {page_title}"
        if should_keep_chunk_text(title_text, "page_title"):
            counter = append_chunk(
                chunks,
                counter=counter,
                page=page,
                kind="page_title",
                text=title_text,
                image_path=image_path,
                page_title=page_title,
                document_markers=document_markers,
                document_labels=document_labels,
                page_type=page_type,
            )

    for marker in document_markers:
        marker_text = f"Marcador estrutural: {clean_text(marker)}"
        if should_keep_chunk_text(marker_text, "document_marker"):
            counter = append_chunk(
                chunks,
                counter=counter,
                page=page,
                kind="document_marker",
                text=marker_text,
                image_path=image_path,
                page_title=page_title,
                document_markers=document_markers,
                document_labels=document_labels,
                page_type=page_type,
            )

    paragraph_buffer: list[str] = []

    def flush_buffer() -> None:
        nonlocal counter, paragraph_buffer
        if not paragraph_buffer:
            return
        text = join_texts(paragraph_buffer)
        for piece in split_long_text(text, max_chars=max_chars):
            if not should_keep_chunk_text(piece, "text"):
                continue
            counter = append_chunk(
                chunks,
                counter=counter,
                page=page,
                kind="text",
                text=piece,
                image_path=image_path,
                page_title=page_title,
                document_markers=document_markers,
                document_labels=document_labels,
                page_type=page_type,
            )
        paragraph_buffer = []

    for block in blocks:
        block_type = clean_text(block.get("type", "other")).lower()
        block_text = clean_text(block.get("text", ""))
        if not block_text:
            continue

        if block_type in {"title", "subtitle", "note", "list", "header", "footer", "caption", "table"}:
            if block_type not in {"caption", "table"} and not _is_block_chunk_worthy(block_text):
                continue
            flush_buffer()
            kind_map = {
                "title": "block_title",
                "subtitle": "block_subtitle",
                "note": "note",
                "list": "list",
                "header": "header",
                "footer": "footer",
                "caption": "caption",
                "table": "table_label",
            }
            prefix_map = {
                "title": "Título do bloco",
                "subtitle": "Subtítulo",
                "note": "Nota",
                "list": "Lista",
                "header": "Cabeçalho",
                "footer": "Rodapé",
                "caption": "Legenda",
                "table": "Tabela",
            }
            kind = kind_map.get(block_type, "text")
            prefix = prefix_map.get(block_type, "Texto")
            for piece in split_long_text(f"{prefix}: {block_text}", max_chars=max_chars):
                if not should_keep_chunk_text(piece, kind):
                    continue
                counter = append_chunk(
                    chunks,
                    counter=counter,
                    page=page,
                    kind=kind,
                    text=piece,
                    image_path=image_path,
                    page_title=page_title,
                    document_markers=document_markers,
                    document_labels=document_labels,
                    page_type=page_type,
                )
        else:
            if _is_block_chunk_worthy(block_text):
                paragraph_buffer.append(block_text)

    flush_buffer()

    for table in tables:
        table_text = join_texts([
            f"Tabela: {clean_text(table.get('title', ''))}" if clean_text(table.get("title", "")) else "Tabela",
            clean_text(table.get("markdown", "")),
        ])
        for piece in split_long_text(table_text, max_chars=max_chars):
            if not should_keep_chunk_text(piece, "table"):
                continue
            counter = append_chunk(
                chunks,
                counter=counter,
                page=page,
                kind="table",
                text=piece,
                image_path=image_path,
                page_title=page_title,
                document_markers=document_markers,
                document_labels=document_labels,
                page_type=page_type,
            )

    for figure in figures:
        figure_text = join_texts([
            f"Legenda: {clean_text(figure.get('caption', ''))}" if clean_text(figure.get("caption", "")) else "",
            f"Descrição visual: {clean_text(figure.get('description', ''))}" if clean_text(figure.get("description", "")) else "",
        ])
        for piece in split_long_text(figure_text, max_chars=max_chars):
            if not should_keep_chunk_text(piece, "figure"):
                continue
            counter = append_chunk(
                chunks,
                counter=counter,
                page=page,
                kind="figure",
                text=piece,
                image_path=image_path,
                page_title=page_title,
                document_markers=document_markers,
                document_labels=document_labels,
                page_type=page_type,
            )

    return chunks