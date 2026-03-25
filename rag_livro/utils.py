from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from openai import OpenAI

from rag_livro.config import OPENAI_API_KEY


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def page_number_from_path(path: Path) -> int:
    match = re.search(r"page_(\d+)\.(png|jpg|jpeg|webp)$", path.name, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Não foi possível extrair número da página de: {path}")
    return int(match.group(1))


def image_to_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(suffix, "application/octet-stream")

    data = image_path.read_bytes()
    encoded = base64.b64encode(data).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def get_openai_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY não configurada")
    return OpenAI(api_key=OPENAI_API_KEY)


def extract_json_object(text: str) -> dict[str, Any] | list[Any] | None:
    text = safe_text(text)
    if not text:
        return None

    try:
        return json.loads(text)
    except Exception:
        pass

    start_obj = text.find("{")
    end_obj = text.rfind("}")
    if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
        snippet = text[start_obj:end_obj + 1]
        try:
            return json.loads(snippet)
        except Exception:
            pass

    start_arr = text.find("[")
    end_arr = text.rfind("]")
    if start_arr != -1 and end_arr != -1 and end_arr > start_arr:
        snippet = text[start_arr:end_arr + 1]
        try:
            return json.loads(snippet)
        except Exception:
            pass

    return None