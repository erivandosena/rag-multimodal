from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import orjson
from PIL import Image

from rag_livro.config import EXTRACTION_LLM_REFINE, EXTRACTION_MODE, OCR_DEBUG_DIR, OCR_SAVE_DEBUG, OPENAI_VISION_MODEL
from rag_livro.ocr_engines import OCRLine, OCRResult, choose_best_result, merge_results, run_paddle, run_tesseract
from rag_livro.preprocess import build_ocr_variants
from rag_livro.utils import extract_json_object, get_openai_client, image_to_data_url, page_number_from_path, safe_text


EXTRACTION_PROMPT = """
Analise esta página de documento em imagem.
Retorne apenas JSON válido com esta estrutura:
{
  "page": 0,
  "page_title": "",
  "page_summary": "",
  "document_labels": [""],
  "document_markers": [""],
  "page_type": "",
  "blocks": [
    {
      "type": "title|subtitle|paragraph|list|table|caption|note|header|footer|other",
      "text": ""
    }
  ],
  "tables": [
    {
      "title": "",
      "markdown": ""
    }
  ],
  "figures": [
    {
      "caption": "",
      "description": ""
    }
  ]
}
Não invente conteúdo.
Preserve nomes estruturais completos quando existirem.
""".strip()


def _normalize_string(text: str) -> str:
    text = safe_text(text)
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text.lower().strip()


def _clean_text(text: str) -> str:
    text = safe_text(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _line_signature(text: str) -> str:
    text = _normalize_string(text)
    text = re.sub(r"\d+", "#", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_similar_line(a: str, b: str) -> bool:
    sa = _line_signature(a)
    sb = _line_signature(b)

    if not sa or not sb:
        return False

    if sa == sb:
        return True

    if sa in sb or sb in sa:
        shorter = min(len(sa), len(sb))
        longer = max(len(sa), len(sb))
        if shorter >= 12 and shorter / max(longer, 1) >= 0.7:
            return True

    ta = set(sa.split())
    tb = set(sb.split())
    if not ta or not tb:
        return False

    overlap = len(ta & tb) / max(min(len(ta), len(tb)), 1)
    return overlap >= 0.8


def _normalize_heading_candidate(text: str) -> str:
    text = _clean_text(text)
    if not text:
        return ""

    tokens = text.split()

    if len(tokens) >= 2 and len(tokens[0]) == 1 and tokens[0].islower():
        text = " ".join(tokens[1:]).strip()

    return text


def _is_short_heading(text: str) -> bool:
    text = _normalize_heading_candidate(text)
    if not text:
        return False

    tokens = re.findall(r"[A-Za-zÀ-ÿ0-9]+", text)
    if not tokens:
        return False

    if len(tokens) > 5:
        return False

    if len(text) > 55:
        return False

    if re.search(r"[,.!?;:]", text):
        return False

    alpha = sum(ch.isalpha() for ch in text)
    total = len(text)
    alpha_ratio = alpha / max(total, 1)

    if alpha_ratio < 0.7:
        return False

    long_tokens = sum(1 for token in tokens if len(token) >= 3)
    if long_tokens < 1:
        return False

    return True


def _line_quality(text: str) -> float:
    text = _clean_text(text)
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
    score += min(len(tokens) * 0.25, 4.0)
    score += min(long_tokens * 0.35, 4.0)
    score += alpha_ratio * 3.0
    score -= other_ratio * 5.0

    if len(text) < 20 and not _is_short_heading(text):
        score -= 1.2

    if len(tokens) <= 2 and not _is_short_heading(text):
        score -= 1.0

    return score


def _deduplicate_lines(lines: list[str]) -> list[str]:
    cleaned: list[str] = []
    signatures: list[str] = []

    for line in lines:
        line = _clean_text(line)
        if not line:
            continue

        if len(line) == 1 and not line.isdigit():
            continue

        signature = _line_signature(line)
        if not signature:
            continue

        duplicate = False
        for existing in signatures:
            if signature == existing:
                duplicate = True
                break
            if signature in existing or existing in signature:
                shorter = min(len(signature), len(existing))
                longer = max(len(signature), len(existing))
                if shorter >= 12 and shorter / max(longer, 1) >= 0.7:
                    duplicate = True
                    break
            if _is_similar_line(signature, existing):
                duplicate = True
                break

        if duplicate:
            continue

        signatures.append(signature)
        cleaned.append(line)

    return cleaned


def _trim_degraded_tail(lines: list[str]) -> list[str]:
    if not lines:
        return lines

    kept: list[str] = []
    bad_streak = 0

    for idx, line in enumerate(lines):
        quality = _line_quality(line)
        if idx < 8:
            kept.append(line)
            continue

        if quality < 0.25:
            bad_streak += 1
        else:
            bad_streak = 0

        if bad_streak >= 4:
            break

        kept.append(line)

    return kept


def _looks_like_cover(lines: list[str]) -> bool:
    sample = [safe_text(line).strip() for line in lines[:12] if safe_text(line).strip()]
    if not sample:
        return False

    total_chars = sum(len(line) for line in sample)
    avg_len = total_chars / max(len(sample), 1)
    short_lines = sum(1 for line in sample if len(line) <= 40)
    alpha_lines = sum(1 for line in sample if sum(ch.isalpha() for ch in line) >= 3)
    punct_lines = sum(1 for line in sample if any(ch in ":;,.!?()[]{}-/" for ch in line))
    dense_lines = sum(1 for line in sample if len(line.split()) >= 8)

    return (
        len(sample) <= 8
        and short_lines >= max(3, len(sample) // 2)
        and alpha_lines >= 2
        and avg_len <= 28
        and dense_lines <= 2
    ) or (
        len(sample) <= 12
        and short_lines >= 6
        and punct_lines <= 4
        and dense_lines <= 3
        and avg_len <= 24
    )


def _extract_document_markers(lines: list[str]) -> list[str]:
    patterns = [
        r"^(m[oó]dulo\s+\d+\s*[-–—:]?\s*.+)$",
        r"^(cap[ií]tulo\s+\d+\s*[-–—:]?\s*.+)$",
        r"^(unidade\s+\d+\s*[-–—:]?\s*.+)$",
        r"^(tema\s+\d+\s*[-–—:]?\s*.+)$",
        r"^(se[cç][aã]o\s+\d+\s*[-–—:]?\s*.+)$",
        r"^(parte\s+\d+\s*[-–—:]?\s*.+)$",
    ]
    results = []
    seen = set()

    for line in lines[:15]:
        cleaned = _clean_text(line)
        normalized = _normalize_string(cleaned)
        if len(cleaned) < 10:
            continue
        for pattern in patterns:
            if re.match(pattern, normalized, flags=re.IGNORECASE):
                if normalized not in seen:
                    seen.add(normalized)
                    results.append(cleaned)
                break
    return results


def _guess_page_type(page_title: str, blocks: list[dict[str, str]]) -> str:
    texts = [page_title] + [block["text"] for block in blocks[:10]]
    joined = _normalize_string(" ".join(texts))

    if _looks_like_cover(texts):
        return "cover"

    if any(token in joined for token in ["sumario", "sumário", "indice", "índice"]):
        return "index"

    if any(token in joined for token in ["atividade", "exercicio", "exercício", "questao", "questão"]):
        return "exercise"

    if any(token in joined for token in ["resumo", "sintese", "síntese"]):
        return "summary"

    if re.search(r"\b(modulo|módulo|capitulo|capítulo|unidade|tema|secao|seção|parte)\s+\d+", joined):
        return "section_opening"

    return "content"


def _extract_labels(page_title: str, page_summary: str, blocks: list[dict[str, str]]) -> list[str]:
    source = " ".join([page_title, page_summary] + [block["text"] for block in blocks[:6]])
    tokens = re.findall(r"[A-Za-zÀ-ÿ0-9º°ª]{2,}", source)

    labels = []
    seen = set()

    for token in tokens:
        key = _normalize_string(token)
        if not key or key.isdigit() or key in seen:
            continue

        seen.add(key)
        labels.append(token)

        if len(labels) >= 12:
            break

    return labels


def _select_page_title(lines: list[str]) -> str:
    for line in lines[:5]:
        candidate = _normalize_heading_candidate(line)
        if _is_short_heading(candidate):
            return candidate

    for line in lines[:3]:
        if _line_quality(line) >= 0.8:
            return line

    return lines[0] if lines else ""


def _group_rows(lines: list[OCRLine]) -> list[list[OCRLine]]:
    if not lines:
        return []

    sorted_lines = sorted(lines, key=lambda line: (line.top, line.left))
    median_height = int(np.median([max(1, line.height) for line in sorted_lines])) if sorted_lines else 20
    y_tol = max(10, int(median_height * 0.7))

    rows: list[list[OCRLine]] = []
    current: list[OCRLine] = []
    current_top = None

    for line in sorted_lines:
        if current_top is None:
            current = [line]
            current_top = line.top
            continue

        if abs(line.top - current_top) <= y_tol:
            current.append(line)
            current_top = int(np.median([item.top for item in current]))
        else:
            rows.append(sorted(current, key=lambda item: item.left))
            current = [line]
            current_top = line.top

    if current:
        rows.append(sorted(current, key=lambda item: item.left))

    return rows


def _merge_row_fragments(row: list[OCRLine]) -> list[OCRLine]:
    if not row:
        return []

    merged: list[OCRLine] = [row[0]]

    for line in row[1:]:
        prev = merged[-1]
        gap = line.left - (prev.left + prev.width)
        same_band = abs(line.top - prev.top) <= max(10, int(max(prev.height, line.height) * 0.6))

        if same_band and gap <= max(18, int(max(prev.height, line.height) * 1.2)):
            new_text = _clean_text(f"{prev.text} {line.text}")
            left = min(prev.left, line.left)
            top = min(prev.top, line.top)
            right = max(prev.left + prev.width, line.left + line.width)
            bottom = max(prev.top + prev.height, line.top + line.height)
            conf = (prev.confidence + line.confidence) / 2.0
            merged[-1] = OCRLine(
                text=new_text,
                confidence=conf,
                source=prev.source,
                left=left,
                top=top,
                width=max(0, right - left),
                height=max(0, bottom - top),
            )
        else:
            merged.append(line)

    return merged


def _row_to_cells(row: list[OCRLine]) -> list[str]:
    row = _merge_row_fragments(sorted(row, key=lambda item: item.left))
    return [_clean_text(item.text) for item in row if _clean_text(item.text)]


def _row_cell_count(row: list[OCRLine]) -> int:
    return len(_row_to_cells(row))


def _find_column_anchors(rows: list[list[OCRLine]]) -> list[int]:
    xs = []

    for row in rows:
        row = _merge_row_fragments(row)
        if len(row) < 2:
            continue
        for cell in row:
            xs.append(cell.left)

    if not xs:
        return []

    xs.sort()
    anchors: list[list[int]] = []

    for x in xs:
        placed = False
        for cluster in anchors:
            if abs(x - int(np.median(cluster))) <= 35:
                cluster.append(x)
                placed = True
                break
        if not placed:
            anchors.append([x])

    return sorted(int(np.median(cluster)) for cluster in anchors if len(cluster) >= 2)


def _is_spatial_table_run(rows: list[list[OCRLine]], page_width: int) -> bool:
    if len(rows) < 2:
        return False

    cell_counts = [_row_cell_count(row) for row in rows]
    multi_rows = sum(1 for count in cell_counts if count >= 2)
    if multi_rows < 2:
        return False

    anchors = _find_column_anchors(rows)
    if len(anchors) < 2:
        return False

    widths = []
    for row in rows:
        if not row:
            continue
        left = min(item.left for item in row)
        right = max(item.left + item.width for item in row)
        widths.append(right - left)

    avg_width = float(np.mean(widths)) if widths else 0.0
    if avg_width < page_width * 0.35:
        return False

    return True


def _normalize_table_rows(rows: list[list[str]]) -> list[list[str]]:
    if not rows:
        return rows

    counts = [len(row) for row in rows if row]
    if not counts:
        return rows

    target = max(set(counts), key=counts.count)
    normalized = []

    for row in rows:
        if len(row) == target:
            normalized.append(row)
        elif len(row) > target:
            normalized.append(row[:target - 1] + [" ".join(row[target - 1:]).strip()])
        else:
            normalized.append(row + [""] * (target - len(row)))

    return normalized


def _table_markdown(rows: list[list[str]]) -> str:
    rows = _normalize_table_rows(rows)
    if not rows:
        return ""

    header = rows[0]
    body = rows[1:] if len(rows) > 1 else []

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]

    for row in body:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines).strip()


def _nearest_heading_above(lines: list[OCRLine], top_limit: int) -> str:
    candidates = []

    for line in lines:
        if line.top >= top_limit:
            break
        text = _clean_text(line.text)
        if _is_short_heading(text):
            candidates.append((line.top, text))

    if not candidates:
        return ""

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _detect_spatial_tables(layout_lines: list[OCRLine], image_width: int) -> list[dict[str, Any]]:
    rows = _group_rows(layout_lines)
    tables: list[dict[str, Any]] = []
    flat = sorted(layout_lines, key=lambda line: (line.top, line.left))

    i = 0
    while i < len(rows):
        run = [rows[i]]
        j = i + 1

        while j < len(rows):
            gap = min(item.top for item in rows[j]) - max(item.top + item.height for item in run[-1])
            if gap > 40:
                break
            run.append(rows[j])
            j += 1

        if _is_spatial_table_run(run, image_width):
            table_rows = [_row_to_cells(row) for row in run]
            table_rows = [row for row in table_rows if row]
            markdown = _table_markdown(table_rows)

            if markdown:
                top_limit = min(item.top for row in run for item in row)
                title = _nearest_heading_above(flat, top_limit)
                consumed = [_clean_text(" ".join(_row_to_cells(row))) for row in run if _row_to_cells(row)]
                tables.append(
                    {
                        "title": title,
                        "markdown": markdown,
                        "_top": top_limit,
                        "_consumed": consumed,
                    }
                )
                i = j
                continue

        i += 1

    return tables


def _table_intro_index(lines: list[str]) -> int:
    for idx, line in enumerate(lines[:15]):
        normalized = _normalize_string(line)
        if "quadro" in normalized or "tabela" in normalized:
            return idx
    return -1


def _detect_textual_tables(lines: list[str], existing_tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if existing_tables:
        return []

    start = _table_intro_index(lines)
    if start == -1:
        return []

    region = lines[start + 1:start + 12]
    region = [line for line in region if line and len(line) >= 10]

    if len(region) < 4:
        return []

    compact = []
    for line in region:
        if len(line) <= 120 and not re.search(r"[.!?]$", line):
            compact.append(line)
        else:
            if len(compact) >= 4:
                break

    if len(compact) < 4:
        return []

    rows = [["Conteúdo"]] + [[line] for line in compact[:10]]
    markdown = _table_markdown(rows)

    return [
        {
            "title": "",
            "markdown": markdown,
            "_top": start,
            "_consumed": compact[:10],
        }
    ]


def _connected_components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components = []

    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue

            stack = [(y, x)]
            visited[y, x] = True
            ys = []
            xs = []

            while stack:
                cy, cx = stack.pop()
                ys.append(cy)
                xs.append(cx)

                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            components.append((min(xs), min(ys), max(xs), max(ys)))

    return components


def _figure_overlap_with_text(rect: tuple[int, int, int, int], lines: list[OCRLine]) -> float:
    x1, y1, x2, y2 = rect
    rect_area = max(1, (x2 - x1) * (y2 - y1))
    overlap = 0

    for line in lines:
        lx1 = line.left
        ly1 = line.top
        lx2 = line.left + line.width
        ly2 = line.top + line.height

        ix1 = max(x1, lx1)
        iy1 = max(y1, ly1)
        ix2 = min(x2, lx2)
        iy2 = min(y2, ly2)

        if ix2 > ix1 and iy2 > iy1:
            overlap += (ix2 - ix1) * (iy2 - iy1)

    return overlap / rect_area


def _nearest_figure_description(rect: tuple[int, int, int, int], lines: list[OCRLine]) -> str:
    x1, y1, x2, y2 = rect
    nearby = []

    for line in lines:
        text = _clean_text(line.text)
        if not text:
            continue

        line_x1 = line.left
        line_y1 = line.top
        line_x2 = line.left + line.width
        line_y2 = line.top + line.height

        right_side = line_x1 >= x2 - 20 and line_x1 <= x2 + 160 and abs(line_y1 - y1) <= 120
        below_side = line_y1 >= y2 - 10 and line_y1 <= y2 + 120 and abs(line_x1 - x1) <= 220

        if right_side or below_side:
            nearby.append((abs(line_y1 - y2) + abs(line_x1 - x1), text))

    nearby.sort(key=lambda item: item[0])
    texts = []
    for _, text in nearby:
        if _line_quality(text) < 0.2:
            continue
        texts.append(text)
        if len(texts) >= 2:
            break

    return " ".join(texts).strip()


def _has_figure_caption_evidence(description: str) -> bool:
    description = _clean_text(description)
    if len(description) < 20:
        return False
    if _line_quality(description) < 0.2:
        return False
    return True


def _detect_figures(image_path: Path, lines: list[OCRLine], tables: list[dict[str, Any]], page_type: str) -> list[dict[str, Any]]:
    image = Image.open(image_path).convert("RGB")
    arr = np.asarray(image, dtype=np.uint8)

    h, w, _ = arr.shape
    block = 8
    gh = h // block
    gw = w // block

    if gh == 0 or gw == 0:
        return []

    cropped = arr[:gh * block, :gw * block]
    grid = cropped.reshape(gh, block, gw, block, 3).transpose(0, 2, 1, 3, 4)
    mean = grid.mean(axis=(2, 3, 4))
    std = grid.std(axis=(2, 3, 4))

    mask = (mean > 35) & (mean < 245) & (std > 18)
    components = _connected_components(mask)
    table_tops = [table.get("_top", -9999) for table in tables]
    figures = []

    for x1g, y1g, x2g, y2g in components:
        x1 = x1g * block
        y1 = y1g * block
        x2 = (x2g + 1) * block
        y2 = (y2g + 1) * block

        width = x2 - x1
        height = y2 - y1
        area = width * height
        aspect = width / max(height, 1)

        if width < w * 0.12 or height < h * 0.08:
            continue

        if area < w * h * 0.02:
            continue

        if aspect < 0.35 or aspect > 4.2:
            continue

        if any(abs(y1 - top) < 140 for top in table_tops):
            continue

        overlap = _figure_overlap_with_text((x1, y1, x2, y2), lines)
        if overlap > 0.22:
            continue

        description = _nearest_figure_description((x1, y1, x2, y2), lines)

        if page_type == "cover":
            continue

        if not _has_figure_caption_evidence(description):
            continue

        figures.append(
            {
                "caption": "",
                "description": description,
                "_top": y1,
            }
        )

    figures.sort(key=lambda item: item["_top"])
    return figures[:4]


def _classify_layout_lines(lines: list[OCRLine], image_width: int, image_height: int) -> tuple[list[OCRLine], list[OCRLine], list[OCRLine]]:
    main_body = []
    side_notes = []
    footer_lines = []

    for line in lines:
        text = _clean_text(line.text)
        if not text:
            continue

        left_ratio = line.left / max(image_width, 1)
        right_ratio = (line.left + line.width) / max(image_width, 1)
        top_ratio = line.top / max(image_height, 1)
        width_ratio = line.width / max(image_width, 1)

        if top_ratio >= 0.92 and width_ratio >= 0.35:
            footer_lines.append(line)
            continue

        if left_ratio >= 0.72 and width_ratio <= 0.28:
            side_notes.append(line)
            continue

        if right_ratio <= 0.26 and width_ratio <= 0.22 and top_ratio > 0.15:
            side_notes.append(line)
            continue

        main_body.append(line)

    return main_body, side_notes, footer_lines


def _build_blocks_from_lines(lines: list[str], tables: list[dict[str, Any]], figures: list[dict[str, Any]], side_notes: list[str]) -> list[dict[str, str]]:
    consumed = set()

    for table in tables:
        for item in table.get("_consumed", []):
            consumed.add(_line_signature(item))

    blocks: list[dict[str, str]] = []
    paragraph: list[str] = []

    def flush() -> None:
        nonlocal paragraph
        text = _clean_text(" ".join(paragraph))
        if text:
            blocks.append({"type": "paragraph", "text": text})
        paragraph = []

    for idx, line in enumerate(lines):
        if _line_signature(line) in consumed:
            flush()
            continue

        normalized = _normalize_string(line)
        word_count = len(re.findall(r"[A-Za-zÀ-ÿ0-9]+", line))
        has_colon = ":" in line
        quality = _line_quality(line)

        if quality < 0.0:
            continue

        if re.match(r"^(m[oó]dulo|cap[ií]tulo|unidade|tema|se[cç][aã]o|parte)\b", normalized):
            flush()
            blocks.append({"type": "title", "text": line})
            continue

        if idx == 0 and _is_short_heading(line):
            flush()
            blocks.append({"type": "title", "text": _normalize_heading_candidate(line)})
            continue

        if _is_short_heading(line) and idx <= 5:
            flush()
            blocks.append({"type": "subtitle", "text": _normalize_heading_candidate(line)})
            continue

        if re.match(r"^[-•●]\s+", line):
            flush()
            blocks.append({"type": "list", "text": line})
            continue

        if has_colon and word_count <= 18 and len(line) <= 160:
            flush()
            blocks.append({"type": "note", "text": line})
            continue

        paragraph.append(line)

    flush()

    for note in side_notes:
        note = _clean_text(note)
        if len(note) < 10 or _line_quality(note) < 0.1:
            continue
        blocks.append({"type": "note", "text": note})

    for idx, table in enumerate(tables, start=1):
        label = f"Tabela {idx}"
        title = _clean_text(table.get("title", ""))
        if title:
            label = f"{label}: {title}"
        blocks.append({"type": "table", "text": label})

    for idx, figure in enumerate(figures, start=1):
        desc = _clean_text(figure.get("description", ""))
        label = f"Figura {idx}"
        if desc:
            label = f"{label}: {desc}"
        blocks.append({"type": "caption", "text": label})

    return blocks


def _choose_best_and_secondary(results: list[OCRResult]) -> tuple[OCRResult, OCRResult]:
    best = choose_best_result(results)
    secondary_candidates = [r for r in results if r.text and r is not best]
    secondary = choose_best_result(secondary_candidates) if secondary_candidates else best
    return best, secondary


def _fallback_structured(page_number: int, image_path: Path, text: str, layout_lines: list[OCRLine]) -> dict[str, Any]:
    image = Image.open(image_path)
    image_width, image_height = image.size

    layout_lines = sorted(layout_lines, key=lambda line: (line.top, line.left))
    main_layout, side_layout, footer_layout = _classify_layout_lines(layout_lines, image_width, image_height)

    lines = [_clean_text(line.text) for line in main_layout]
    lines = [line for line in lines if line]
    lines = _deduplicate_lines(lines)
    lines = _trim_degraded_tail(lines)

    page_title = _select_page_title(lines)
    preliminary_blocks = [{"type": "paragraph", "text": line} for line in lines[:10]]
    page_type = _guess_page_type(page_title, preliminary_blocks)

    tables = _detect_spatial_tables(main_layout, image_width)
    tables.extend(_detect_textual_tables(lines, tables))
    figures = _detect_figures(image_path, main_layout, tables, page_type)

    side_notes = [_clean_text(line.text) for line in side_layout if _clean_text(line.text)]
    side_notes = _deduplicate_lines(side_notes)

    blocks = _build_blocks_from_lines(lines, tables, figures, side_notes)
    page_summary = "\n\n".join(block["text"] for block in blocks[:6])[:700].strip()
    document_markers = _extract_document_markers(lines)
    page_type = _guess_page_type(page_title, blocks)
    document_labels = _extract_labels(page_title, page_summary, blocks)

    clean_tables = [{"title": _clean_text(item.get("title", "")), "markdown": _clean_text(item.get("markdown", ""))} for item in tables if _clean_text(item.get("markdown", ""))]
    clean_figures = [{"caption": _clean_text(item.get("caption", "")), "description": _clean_text(item.get("description", ""))} for item in figures if _clean_text(item.get("caption", "")) or _clean_text(item.get("description", ""))]

    return {
        "page": page_number,
        "image_path": str(image_path),
        "page_title": page_title,
        "page_summary": page_summary,
        "document_labels": document_labels,
        "document_markers": document_markers,
        "page_type": page_type,
        "blocks": blocks,
        "tables": clean_tables,
        "figures": clean_figures,
    }


def _normalize_llm_parsed(page_number: int, image_path: Path, parsed: dict[str, Any]) -> dict[str, Any]:
    page_title = _clean_text(parsed.get("page_title"))
    page_summary = _clean_text(parsed.get("page_summary"))
    document_labels = [safe_text(x) for x in parsed.get("document_labels", []) if safe_text(x)]
    document_markers = [safe_text(x) for x in parsed.get("document_markers", []) if safe_text(x)]
    page_type = _clean_text(parsed.get("page_type"))

    blocks = []
    for block in parsed.get("blocks", []):
        if not isinstance(block, dict):
            continue
        block_type = _clean_text(block.get("type") or "other").lower()
        text = _clean_text(block.get("text"))
        if text:
            blocks.append({"type": block_type or "other", "text": text})

    tables = []
    for table in parsed.get("tables", []):
        if not isinstance(table, dict):
            continue
        title = _clean_text(table.get("title"))
        markdown = _clean_text(table.get("markdown"))
        if markdown:
            tables.append({"title": title, "markdown": markdown})

    figures = []
    for figure in parsed.get("figures", []):
        if not isinstance(figure, dict):
            continue
        caption = _clean_text(figure.get("caption"))
        description = _clean_text(figure.get("description"))
        if caption or description:
            figures.append({"caption": caption, "description": description})

    if not page_summary and blocks:
        page_summary = "\n\n".join(block["text"] for block in blocks[:6])[:700].strip()

    if not document_markers:
        document_markers = _extract_document_markers([block["text"] for block in blocks[:10]])

    if not page_type:
        page_type = _guess_page_type(page_title, blocks)

    if not document_labels:
        document_labels = _extract_labels(page_title, page_summary, blocks)

    return {
        "page": page_number,
        "image_path": str(image_path),
        "page_title": page_title,
        "page_summary": page_summary,
        "document_labels": document_labels,
        "document_markers": document_markers,
        "page_type": page_type,
        "blocks": blocks,
        "tables": tables,
        "figures": figures,
    }


def _save_debug(page_number: int, payload: dict[str, Any]) -> None:
    if not OCR_SAVE_DEBUG:
        return
    OCR_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    path = OCR_DEBUG_DIR / f"page_{page_number:04d}.json"
    path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))


def _best_heading_line(results: list[OCRResult]) -> str:
    candidates: list[tuple[float, str]] = []

    for result in results:
        for line in result.lines[:3]:
            text = _normalize_heading_candidate(line.text)
            if not _is_short_heading(text):
                continue

            alpha = sum(ch.isalpha() for ch in text)
            total = len(text)
            alpha_ratio = alpha / max(total, 1)
            word_count = len(re.findall(r"[A-Za-zÀ-ÿ0-9]+", text))

            score = 0.0
            score += line.confidence / 100.0
            score += alpha_ratio
            score += min(word_count * 0.15, 0.9)

            candidates.append((score, text))

    if not candidates:
        return ""

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _inject_heading(merged: OCRResult, heading: str) -> OCRResult:
    heading = _normalize_heading_candidate(heading)
    if not heading:
        return merged

    current_lines = [_clean_text(line.text) for line in merged.lines if _clean_text(line.text)]

    for line in current_lines[:5]:
        if _is_similar_line(line, heading):
            return merged

    new_lines = [OCRLine(text=heading, confidence=merged.avg_confidence, source="heading", left=0, top=0, width=0, height=0)] + merged.lines
    new_text_lines = [heading] + current_lines
    new_text_lines = _deduplicate_lines(new_text_lines)

    return OCRResult(
        engine=merged.engine,
        variant=merged.variant,
        text="\n".join(new_text_lines).strip(),
        avg_confidence=merged.avg_confidence,
        lines=new_lines,
    )


def _deduplicate_ocr_lines(lines: list[OCRLine]) -> list[OCRLine]:
    kept: list[OCRLine] = []
    seen: list[str] = []

    for line in sorted(lines, key=lambda item: (item.top, item.left)):
        text = _clean_text(line.text)
        if not text:
            continue

        sig = _line_signature(text)
        duplicate = False

        for existing in seen:
            if sig == existing:
                duplicate = True
                break
            if sig in existing or existing in sig:
                shorter = min(len(sig), len(existing))
                longer = max(len(sig), len(existing))
                if shorter >= 12 and shorter / max(longer, 1) >= 0.7:
                    duplicate = True
                    break

        if duplicate:
            continue

        seen.append(sig)
        kept.append(
            OCRLine(
                text=text,
                confidence=line.confidence,
                source=line.source,
                left=line.left,
                top=line.top,
                width=line.width,
                height=line.height,
            )
        )

    return kept


def extract_page_local(image_path: Path) -> dict[str, Any]:
    page_number = page_number_from_path(image_path)
    variants = build_ocr_variants(image_path)

    results = []
    per_variant = []

    for variant_name, img in variants.items():
        tesseract_result = run_tesseract(img, variant_name)
        paddle_result = run_paddle(img, variant_name)

        if tesseract_result.text:
            results.append(tesseract_result)
            per_variant.append(
                {
                    "engine": tesseract_result.engine,
                    "variant": tesseract_result.variant,
                    "avg_confidence": tesseract_result.avg_confidence,
                    "text_preview": tesseract_result.text[:240],
                }
            )

        if paddle_result.text:
            results.append(paddle_result)
            per_variant.append(
                {
                    "engine": paddle_result.engine,
                    "variant": paddle_result.variant,
                    "avg_confidence": paddle_result.avg_confidence,
                    "text_preview": paddle_result.text[:240],
                }
            )

    best, secondary = _choose_best_and_secondary(results)
    merged = merge_results(best, secondary)

    heading = _best_heading_line(results)
    merged = _inject_heading(merged, heading)

    merged_lines = [_clean_text(line) for line in merged.text.splitlines()]
    merged_lines = [line for line in merged_lines if line]
    merged_lines = _deduplicate_lines(merged_lines)
    merged_lines = _trim_degraded_tail(merged_lines)
    merged_text = "\n".join(merged_lines).strip()

    merged_layout_lines = _deduplicate_ocr_lines(merged.lines)
    allowed = set(merged_lines)
    merged_layout_lines = [line for line in merged_layout_lines if _clean_text(line.text) in allowed or _clean_text(line.text) == heading]

    merged = OCRResult(
        engine=merged.engine,
        variant=merged.variant,
        text=merged_text,
        avg_confidence=merged.avg_confidence,
        lines=merged_layout_lines,
    )

    parsed = _fallback_structured(page_number, image_path, merged.text, merged.lines)

    _save_debug(
        page_number,
        {
            "page": page_number,
            "best_engine": best.engine,
            "best_variant": best.variant,
            "best_avg_confidence": best.avg_confidence,
            "secondary_engine": secondary.engine,
            "secondary_variant": secondary.variant,
            "secondary_avg_confidence": secondary.avg_confidence,
            "merged_engine": merged.engine,
            "merged_variant": merged.variant,
            "merged_avg_confidence": merged.avg_confidence,
            "merged_text": merged.text,
            "detected_heading": heading,
            "detected_tables": len(parsed.get("tables", [])),
            "detected_figures": len(parsed.get("figures", [])),
            "page_type_guess": parsed.get("page_type"),
            "candidates": per_variant,
        },
    )

    return parsed


def extract_page_llm(image_path: Path) -> dict[str, Any]:
    page_number = page_number_from_path(image_path)
    client = get_openai_client()
    response = client.responses.create(
        model=OPENAI_VISION_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": EXTRACTION_PROMPT},
                    {"type": "input_image", "image_url": image_to_data_url(image_path)},
                ],
            }
        ],
    )
    parsed = extract_json_object(response.output_text)
    if not isinstance(parsed, dict):
        return extract_page_local(image_path)
    return _normalize_llm_parsed(page_number, image_path, parsed)


def extract_page_local_with_llm_refine(image_path: Path) -> dict[str, Any]:
    local = extract_page_local(image_path)

    if not EXTRACTION_LLM_REFINE:
        return local

    client = get_openai_client()
    prompt = (
        "Refine a estrutura do OCR abaixo sem inventar conteúdo. "
        "Mantenha apenas informação que esteja sustentada pelo texto.\n\n"
        f"OCR estruturado atual:\n{orjson.dumps(local).decode()}"
    )

    response = client.responses.create(
        model=OPENAI_VISION_MODEL,
        input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
    )

    parsed = extract_json_object(response.output_text)
    if not isinstance(parsed, dict):
        return local

    return _normalize_llm_parsed(local["page"], image_path, parsed)


def extract_page(image_path: Path) -> dict[str, Any]:
    mode = EXTRACTION_MODE

    if mode == "local":
        return extract_page_local_with_llm_refine(image_path)

    if mode == "llm":
        return extract_page_llm(image_path)

    if mode == "hybrid":
        local = extract_page_local(image_path)
        if local.get("document_markers") or len(local.get("page_summary", "")) >= 180:
            return local
        return extract_page_llm(image_path)

    raise ValueError(f"EXTRACTION_MODE inválido: {mode}. Use 'local', 'llm' ou 'hybrid'.")