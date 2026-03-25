from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass

from PIL import Image

from rag_livro.config import OCR_ENABLE_PADDLE, OCR_ENABLE_TESSERACT, OCR_LANG, OCR_MIN_CONFIDENCE

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None


@dataclass
class OCRLine:
    text: str
    confidence: float
    source: str
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0


@dataclass
class OCRResult:
    engine: str
    variant: str
    text: str
    avg_confidence: float
    lines: list[OCRLine]


_paddle_instance = None
_paddle_unavailable_reason = None


def _normalize_text(text: str) -> str:
    text = text or ""
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def _clean_ocr_line(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)
    return text.strip()


def _line_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-zÀ-ÿ0-9]+", text or "")


def _is_short_title_like(text: str) -> bool:
    text = _clean_ocr_line(text)
    if not text:
        return False

    tokens = _line_tokens(text)
    if not tokens:
        return False

    if len(tokens) > 6:
        return False

    if len(text) > 80:
        return False

    if re.search(r"[.!?]$", text):
        return False

    alpha = sum(ch.isalpha() for ch in text)
    total = len(text)
    alpha_ratio = alpha / max(total, 1)

    if alpha_ratio < 0.55:
        return False

    return True


def _line_quality(text: str) -> float:
    text = _clean_ocr_line(text)
    if not text:
        return -10.0

    total = len(text)
    alpha = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    spaces = sum(ch.isspace() for ch in text)
    punctuation = sum(ch in ".,;:!?()-/[]{}" for ch in text)
    other = total - alpha - digits - spaces - punctuation

    tokens = _line_tokens(text)
    token_count = len(tokens)
    long_tokens = sum(1 for tok in tokens if len(tok) >= 3)
    singletons = sum(1 for tok in tokens if len(tok) == 1)

    alpha_ratio = alpha / max(total, 1)
    other_ratio = other / max(total, 1)

    score = 0.0
    score += min(token_count * 0.35, 4.0)
    score += min(long_tokens * 0.45, 5.0)
    score += alpha_ratio * 4.0
    score -= other_ratio * 6.0
    score -= min(singletons * 0.35, 2.5)

    if total < 4:
        score -= 3.0

    if _is_short_title_like(text):
        score += 1.2

    return score


def _quality_score(text: str, avg_confidence: float) -> float:
    text = text or ""
    stripped = text.strip()
    if not stripped:
        return -10.0

    lines = [_clean_ocr_line(line) for line in text.splitlines() if _clean_ocr_line(line)]
    tokens = _line_tokens(stripped)

    total = len(stripped)
    alpha = sum(ch.isalpha() for ch in stripped)
    digits = sum(ch.isdigit() for ch in stripped)
    spaces = sum(ch.isspace() for ch in stripped)
    punctuation = sum(ch in ".,;:!?()-/[]{}" for ch in stripped)
    other = total - alpha - digits - spaces - punctuation

    alpha_ratio = alpha / max(total, 1)
    other_ratio = other / max(total, 1)

    long_tokens = sum(1 for tok in tokens if len(tok) >= 3)
    singletons = sum(1 for tok in tokens if len(tok) == 1)
    useful_lines = sum(1 for line in lines if _line_quality(line) > 0.5)
    bad_lines = sum(1 for line in lines if _line_quality(line) < -0.5)
    short_title_lines = sum(1 for line in lines[:6] if _is_short_title_like(line))

    score = 0.0
    score += avg_confidence / 140.0
    score += min(long_tokens * 0.08, 8.0)
    score += useful_lines * 0.22
    score += short_title_lines * 0.35
    score += alpha_ratio * 2.5
    score -= other_ratio * 5.0
    score -= min(singletons * 0.08, 4.0)
    score -= bad_lines * 0.18

    if len(stripped) < 24:
        score -= 1.5

    return score


def _map_paddle_lang(lang: str) -> str:
    lang = (lang or "").strip().lower()

    if lang in {"por", "pt", "pt-br", "pt_br"}:
        return "pt"

    if lang in {"eng", "en"}:
        return "en"

    return "pt"


def _get_paddle():
    global _paddle_instance, _paddle_unavailable_reason

    if _paddle_instance is not None:
        return _paddle_instance

    if _paddle_unavailable_reason is not None:
        raise RuntimeError(_paddle_unavailable_reason)

    if not OCR_ENABLE_PADDLE:
        _paddle_unavailable_reason = "PaddleOCR desabilitado por configuração"
        raise RuntimeError(_paddle_unavailable_reason)

    if PaddleOCR is None:
        _paddle_unavailable_reason = "paddleocr não está instalado"
        raise RuntimeError(_paddle_unavailable_reason)

    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    paddle_lang = _map_paddle_lang(OCR_LANG)

    try:
        _paddle_instance = PaddleOCR(
            use_angle_cls=True,
            lang=paddle_lang,
            show_log=False,
        )
        return _paddle_instance
    except Exception as e:
        _paddle_unavailable_reason = f"Falha ao inicializar PaddleOCR: {e}"
        raise RuntimeError(_paddle_unavailable_reason) from e


def _should_keep_line(text: str) -> bool:
    text = _clean_ocr_line(text)
    if not text:
        return False

    total = len(text)
    alpha = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    spaces = sum(ch.isspace() for ch in text)
    punctuation = sum(ch in ".,;:!?()-/[]{}" for ch in text)
    other = total - alpha - digits - spaces - punctuation

    tokens = _line_tokens(text)
    long_tokens = sum(1 for tok in tokens if len(tok) >= 3)
    alpha_ratio = alpha / max(total, 1)
    other_ratio = other / max(total, 1)

    if len(text) == 1 and not text.isdigit():
        return False

    if len(text) <= 2 and alpha < 2:
        return False

    if not tokens:
        return False

    if alpha_ratio < 0.45 and digits == 0:
        return False

    if other_ratio > 0.35:
        return False

    if len(tokens) <= 2 and not _is_short_title_like(text):
        return False

    if len(tokens) >= 3 and long_tokens == 0:
        return False

    if _line_quality(text) <= -0.5:
        return False

    return True


def run_tesseract(img: Image.Image, variant_name: str) -> OCRResult:
    if not OCR_ENABLE_TESSERACT or pytesseract is None:
        return OCRResult(engine="tesseract", variant=variant_name, text="", avg_confidence=0.0, lines=[])

    data = pytesseract.image_to_data(
        img,
        lang=OCR_LANG,
        output_type=pytesseract.Output.DICT,
        config="--oem 3 --psm 6",
    )

    grouped: dict[tuple[int, int, int], list[tuple[int, int, int, int, str, float]]] = {}
    total = len(data.get("text", []))

    for i in range(total):
        text = str(data["text"][i]).strip()
        if not text:
            continue

        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1

        if conf < OCR_MIN_CONFIDENCE:
            continue

        key = (
            int(data["block_num"][i]),
            int(data["par_num"][i]),
            int(data["line_num"][i]),
        )
        left = int(data["left"][i])
        top = int(data["top"][i])
        width = int(data["width"][i])
        height = int(data["height"][i])
        grouped.setdefault(key, []).append((left, top, width, height, text, conf))

    lines: list[OCRLine] = []
    confidences = []

    for key in sorted(grouped.keys()):
        parts = sorted(grouped[key], key=lambda x: x[0])
        text = " ".join(part[4] for part in parts).strip()
        text = _clean_ocr_line(text)
        if not _should_keep_line(text):
            continue

        confs = [part[5] for part in parts]
        avg = sum(confs) / len(confs)
        left = min(part[0] for part in parts)
        top = min(part[1] for part in parts)
        right = max(part[0] + part[2] for part in parts)
        bottom = max(part[1] + part[3] for part in parts)

        lines.append(
            OCRLine(
                text=text,
                confidence=avg,
                source="tesseract",
                left=left,
                top=top,
                width=max(0, right - left),
                height=max(0, bottom - top),
            )
        )
        confidences.extend(confs)

    full_text = "\n".join(line.text for line in lines).strip()
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    return OCRResult(
        engine="tesseract",
        variant=variant_name,
        text=full_text,
        avg_confidence=avg_conf,
        lines=lines,
    )


def run_paddle(img: Image.Image, variant_name: str) -> OCRResult:
    try:
        ocr = _get_paddle()
    except Exception:
        return OCRResult(engine="paddle", variant=variant_name, text="", avg_confidence=0.0, lines=[])

    try:
        result = ocr.ocr(img, cls=True)
    except Exception:
        return OCRResult(engine="paddle", variant=variant_name, text="", avg_confidence=0.0, lines=[])

    lines: list[OCRLine] = []
    confidences = []

    if result and result[0]:
        for item in result[0]:
            text = str(item[1][0]).strip()
            text = _clean_ocr_line(text)
            conf = float(item[1][1]) * 100.0

            if conf < OCR_MIN_CONFIDENCE:
                continue

            if not _should_keep_line(text):
                continue

            box = item[0]
            xs = [int(pt[0]) for pt in box]
            ys = [int(pt[1]) for pt in box]
            left = min(xs)
            top = min(ys)
            right = max(xs)
            bottom = max(ys)

            lines.append(
                OCRLine(
                    text=text,
                    confidence=conf,
                    source="paddle",
                    left=left,
                    top=top,
                    width=max(0, right - left),
                    height=max(0, bottom - top),
                )
            )
            confidences.append(conf)

    full_text = "\n".join(line.text for line in lines).strip()
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    return OCRResult(
        engine="paddle",
        variant=variant_name,
        text=full_text,
        avg_confidence=avg_conf,
        lines=lines,
    )


def choose_best_result(results: list[OCRResult]) -> OCRResult:
    non_empty = [r for r in results if (r.text or "").strip()]
    if not non_empty:
        return OCRResult(engine="none", variant="none", text="", avg_confidence=0.0, lines=[])

    ranked = sorted(
        non_empty,
        key=lambda r: (
            _quality_score(r.text, r.avg_confidence),
            len(r.text or ""),
            r.avg_confidence,
        ),
        reverse=True,
    )
    return ranked[0]


def merge_results(primary: OCRResult, secondary: OCRResult) -> OCRResult:
    if not primary.text and secondary.text:
        return secondary
    if not secondary.text:
        return primary

    merged_lines: list[OCRLine] = []
    seen: list[str] = []

    def add_lines(lines: list[OCRLine]) -> None:
        for line in lines:
            if not _should_keep_line(line.text):
                continue

            key = _normalize_text(line.text)
            if not key:
                continue

            duplicate = False
            for existing in seen:
                if key == existing:
                    duplicate = True
                    break
                if key in existing or existing in key:
                    shorter = min(len(key), len(existing))
                    longer = max(len(key), len(existing))
                    if shorter >= 10 and shorter / max(longer, 1) >= 0.8:
                        duplicate = True
                        break

            if duplicate:
                continue

            merged_lines.append(line)
            seen.append(key)

    add_lines(primary.lines)
    add_lines(secondary.lines)

    merged_lines.sort(key=lambda line: (line.top, line.left))
    merged_text = "\n".join(line.text for line in merged_lines).strip()
    avg_conf = (primary.avg_confidence + secondary.avg_confidence) / 2.0

    return OCRResult(
        engine=f"{primary.engine}+{secondary.engine}",
        variant=f"{primary.variant}+{secondary.variant}",
        text=merged_text,
        avg_confidence=avg_conf,
        lines=merged_lines,
    )