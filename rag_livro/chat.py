from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from rag_livro.config import (
    ANSWER_MODE,
    CHUNKS_FILE,
    HYBRID_FINAL_TOP_K,
    HYBRID_LEXICAL_TOP_K,
    HYBRID_VECTOR_TOP_K,
    LOCAL_ANSWER_MAX_CHUNKS,
    MAX_IMAGES_IN_ANSWER,
    MIN_LOCAL_EVIDENCE_SCORE,
    MIN_LOCAL_MATCHING_CHUNKS,
    OPENAI_CHAT_MODEL,
)
from rag_livro.utils import get_openai_client, image_to_data_url
from rag_livro.vectorstore import get_collection


STOPWORDS = {
    "a", "as", "o", "os", "um", "uma", "uns", "umas", "de", "da", "das", "do", "dos",
    "e", "é", "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "sob",
    "sobre", "entre", "ao", "aos", "à", "às", "que", "se", "são", "ser", "foi", "era",
    "como", "qual", "quais", "quem", "onde", "quando", "porque", "porquê", "isso",
    "isto", "aquilo", "me", "te", "lhe", "lhes", "seu", "sua", "seus", "suas", "meu",
    "minha", "meus", "minhas", "teu", "tua", "teus", "tuas", "num", "numa", "nuns",
    "numas", "há", "tem", "têm", "mais", "menos", "muito", "muita", "muitos", "muitas",
    "dos", "das", "deles", "delas",
}

STRUCTURAL_ENTITY_PATTERN = re.compile(
    r"\b(modulo|módulo|capitulo|capítulo|unidade|tema|secao|seção|parte)\s+\d+\b",
    flags=re.IGNORECASE,
)

STRUCTURAL_NAME_PATTERN = re.compile(
    r"((?:M[oó]dulo|Cap[ií]tulo|Unidade|Tema|Se[cç][aã]o|Parte)\s*\d+\s*[-–—:]?\s*[A-ZÁÀÂÃÉÊÍÓÔÕÚÇa-z0-9 ,]+)",
    flags=re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    text = text or ""
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text.lower().strip()


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    tokens = re.findall(r"[a-z0-9]+", normalized)
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def unique_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


@lru_cache(maxsize=1)
def load_all_chunks() -> list[dict]:
    rows = []
    if not CHUNKS_FILE.exists():
        return rows
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def lexical_features(question: str, text: str) -> dict:
    q_tokens = unique_preserve_order(tokenize(question))
    t_norm = normalize_text(text)
    t_tokens = set(tokenize(text))

    overlap = [token for token in q_tokens if token in t_tokens]
    overlap_count = len(overlap)

    score = 0.0
    if q_tokens:
        score += overlap_count / len(q_tokens)

    q_norm = normalize_text(question)
    if q_norm and q_norm in t_norm:
        score += 2.0

    bigrams = [f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)]
    matched_bigrams = [bg for bg in bigrams if bg in t_norm]

    if matched_bigrams:
        score += 0.8 * len(matched_bigrams)
    if overlap_count >= 2:
        score += 0.6
    if overlap_count >= 3:
        score += 0.6

    return {
        "score": score,
        "overlap_tokens": overlap,
        "overlap_count": overlap_count,
        "matched_bigrams": matched_bigrams,
    }


def semantic_bonus(distance) -> float:
    if distance is None:
        return 0.0
    try:
        d = float(distance)
    except Exception:
        return 0.0
    if d <= 0.20:
        return 1.1
    if d <= 0.35:
        return 0.8
    if d <= 0.50:
        return 0.5
    if d <= 0.70:
        return 0.2
    return 0.0


def reciprocal_rank(rank: int) -> float:
    return 1.0 / (rank + 10)


def query_intent(question: str) -> dict:
    q = normalize_text(question)
    number_match = re.search(r"\b(\d{1,3})\b", q)
    wants_name = any(token in q for token in ["nome", "nomes", "titulo", "título", "qual", "quais", "listar", "lista"])
    wants_structure = bool(STRUCTURAL_ENTITY_PATTERN.search(q))
    return {
        "wants_structured_lookup": wants_name and wants_structure,
        "requested_number": number_match.group(1) if number_match else "",
    }


def is_structural_name(text: str) -> bool:
    return bool(STRUCTURAL_ENTITY_PATTERN.search(normalize_text(text)))


def looks_like_generic_heading(text: str) -> bool:
    normalized = normalize_text(text)
    token_count = len(re.findall(r"[a-z0-9]+", normalized))
    char_count = len(normalized)
    return token_count <= 2 and char_count <= 18 and not is_structural_name(text)


def vector_retrieve(question: str, top_k: int) -> list[dict]:
    collection = get_collection()
    result = collection.query(
        query_texts=[question],
        n_results=top_k,
    )
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    ids = result.get("ids", [[]])[0]
    distances = result.get("distances", [[]])[0] if result.get("distances") else [None] * len(docs)

    rows = []
    for rank, (chunk_id, text, meta, distance) in enumerate(zip(ids, docs, metas, distances), start=1):
        rows.append(
            {
                "chunk_id": chunk_id,
                "text": text or "",
                "metadata": meta or {},
                "distance": distance,
                "vector_rank": rank,
            }
        )
    return rows


def lexical_retrieve(question: str, top_k: int) -> list[dict]:
    rows = []

    for item in load_all_chunks():
        text = item.get("text", "")
        features = lexical_features(question, text)
        score = features["score"]

        kind = item.get("kind", "")
        if kind == "document_marker":
            score += 1.2
        elif kind == "block_title":
            score += 0.7
        elif kind == "page_title":
            score += 0.2
        elif kind == "page_summary":
            score += 0.3

        if looks_like_generic_heading(text):
            score -= 0.8

        if score <= 0:
            continue

        rows.append(
            {
                "chunk_id": item["chunk_id"],
                "text": text or "",
                "metadata": {
                    "page": item.get("page"),
                    "kind": item.get("kind"),
                    "image_path": item.get("image_path"),
                    "page_title": item.get("page_title", ""),
                    "document_markers": ", ".join(item.get("document_markers", []) or []),
                    "document_labels": ", ".join(item.get("document_labels", []) or []),
                    "page_type": item.get("page_type", ""),
                },
                "distance": None,
                "lexical_rank": 0,
                "lexical_score": score,
                "overlap_tokens": features["overlap_tokens"],
                "overlap_count": features["overlap_count"],
                "matched_bigrams": features["matched_bigrams"],
            }
        )

    rows.sort(
        key=lambda x: (
            x.get("lexical_score", 0.0),
            x.get("overlap_count", 0),
        ),
        reverse=True,
    )

    selected = rows[:top_k]
    for rank, row in enumerate(selected, start=1):
        row["lexical_rank"] = rank

    return selected


def merge_results(question: str, vector_rows: list[dict], lexical_rows: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}

    for row in vector_rows:
        merged[row["chunk_id"]] = {
            "chunk_id": row["chunk_id"],
            "text": row["text"],
            "metadata": row["metadata"],
            "distance": row.get("distance"),
            "vector_rank": row.get("vector_rank"),
            "lexical_rank": None,
            "lexical_score": 0.0,
            "overlap_tokens": [],
            "overlap_count": 0,
            "matched_bigrams": [],
        }

    for row in lexical_rows:
        existing = merged.get(row["chunk_id"])
        if existing:
            existing["lexical_rank"] = row.get("lexical_rank")
            existing["lexical_score"] = row.get("lexical_score", 0.0)
            existing["overlap_tokens"] = row.get("overlap_tokens", [])
            existing["overlap_count"] = row.get("overlap_count", 0)
            existing["matched_bigrams"] = row.get("matched_bigrams", [])
        else:
            merged[row["chunk_id"]] = row

    reranked = []
    for item in merged.values():
        score = 0.0

        if item.get("vector_rank"):
            score += 1.2 * reciprocal_rank(item["vector_rank"])
            score += semantic_bonus(item.get("distance"))

        if item.get("lexical_rank"):
            score += 2.0 * reciprocal_rank(item["lexical_rank"])
            score += item.get("lexical_score", 0.0)

        kind = item["metadata"].get("kind")
        if kind == "document_marker":
            score += 1.2
        elif kind == "block_title":
            score += 0.7
        elif kind == "page_title":
            score += 0.2

        if looks_like_generic_heading(item.get("text", "")):
            score -= 0.8

        item["relevance_score"] = score
        reranked.append(item)

    reranked.sort(
        key=lambda x: (
            x.get("relevance_score", 0.0),
            x.get("overlap_count", 0),
            -(x.get("distance") if isinstance(x.get("distance"), (int, float)) else 9999),
        ),
        reverse=True,
    )
    return reranked[:HYBRID_FINAL_TOP_K]


def retrieve(question: str) -> list[dict]:
    vector_rows = vector_retrieve(question, HYBRID_VECTOR_TOP_K)
    lexical_rows = lexical_retrieve(question, HYBRID_LEXICAL_TOP_K)
    return merge_results(question, vector_rows, lexical_rows)


def best_evidence(results: list[dict]) -> list[dict]:
    return [
        item
        for item in results
        if item.get("relevance_score", 0.0) >= MIN_LOCAL_EVIDENCE_SCORE
        and item.get("overlap_count", 0) >= 1
    ]


def pages_from_results(results: list[dict]) -> list[int]:
    return sorted(
        {
            item["metadata"].get("page")
            for item in results
            if item["metadata"].get("page") is not None
        }
    )


def compact_snippet(text: str, max_chars: int = 420) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def build_context(results: list[dict]) -> str:
    parts = []
    for item in results:
        page = item["metadata"].get("page")
        kind = item["metadata"].get("kind")
        page_title = item["metadata"].get("page_title", "")
        page_type = item["metadata"].get("page_type", "")
        markers = item["metadata"].get("document_markers", "")
        text = item["text"]

        header = f"[Página {page} | tipo {kind}"
        if page_title:
            header += f" | título {page_title}"
        if page_type:
            header += f" | classe {page_type}"
        if markers:
            header += f" | marcadores {markers}"
        header += "]"
        parts.append(f"{header}\n{text}")
    return "\n\n".join(parts).strip()


def select_image_paths(results: list[dict], limit: int | None = None) -> list[Path]:
    seen = set()
    selected = []
    max_items = limit or MAX_IMAGES_IN_ANSWER
    for item in results:
        image_path = item["metadata"].get("image_path")
        if not image_path or image_path in seen:
            continue
        path = Path(image_path)
        if not path.exists():
            continue
        seen.add(image_path)
        selected.append(path)
        if len(selected) >= max_items:
            break
    return selected


def structured_lookup(question: str, results: list[dict]) -> list[str]:
    intent = query_intent(question)
    if not intent["wants_structured_lookup"]:
        return []

    number = intent["requested_number"]
    q_tokens = set(tokenize(question))
    candidates = []
    seen = set()

    sources = []
    for item in results:
        sources.append((item["metadata"].get("document_markers", ""), item["metadata"].get("page")))
        sources.append((item["metadata"].get("page_title", ""), item["metadata"].get("page")))
        sources.append((item.get("text", ""), item["metadata"].get("page")))

    for text, page in sources:
        if not text:
            continue

        for match in STRUCTURAL_NAME_PATTERN.finditer(text):
            value = match.group(1).strip()
            value_norm = normalize_text(value)

            if not is_structural_name(value):
                continue

            if looks_like_generic_heading(value):
                continue

            if number and not re.search(rf"\b{re.escape(number)}\b", value_norm):
                continue

            value_tokens = set(tokenize(value))
            overlap = len(q_tokens.intersection(value_tokens))

            if overlap == 0 and len(q_tokens) > 0:
                continue

            if value_norm not in seen:
                seen.add(value_norm)
                candidates.append((value, page, overlap))

    candidates.sort(key=lambda x: (x[2], -(x[1] or 9999)), reverse=True)
    return [value for value, _, _ in candidates]


def build_local_answer(question: str, results: list[dict]) -> str:
    if not results:
        return "Não encontrei trechos relevantes para responder."

    evidence = best_evidence(results)

    if len(evidence) < MIN_LOCAL_MATCHING_CHUNKS:
        pages = pages_from_results(results[:LOCAL_ANSWER_MAX_CHUNKS])
        answer = "Não encontrei evidência suficiente nos trechos recuperados para responder com segurança."
        if pages:
            answer += f"\n\nPáginas recuperadas para inspeção: {', '.join(str(p) for p in pages)}"
        return answer

    structured = structured_lookup(question, evidence)
    if structured:
        pages = pages_from_results(evidence[:LOCAL_ANSWER_MAX_CHUNKS])
        answer = "Os nomes estruturais encontrados nos trechos recuperados são:\n\n"
        answer += "\n".join(f"- {item}" for item in structured[:10])
        if pages:
            answer += f"\n\nPáginas: {', '.join(str(p) for p in pages)}"
        return answer

    if query_intent(question)["wants_structured_lookup"]:
        pages = pages_from_results(evidence[:LOCAL_ANSWER_MAX_CHUNKS])
        answer = "Não encontrei nomes estruturais completos com evidência suficiente nos trechos recuperados."
        if pages:
            answer += f"\n\nPáginas recuperadas para inspeção: {', '.join(str(p) for p in pages)}"
        return answer

    selected = evidence[:LOCAL_ANSWER_MAX_CHUNKS]
    pages = pages_from_results(selected)

    parts = []
    for item in selected:
        page = item["metadata"].get("page")
        kind = item["metadata"].get("kind")
        snippet = compact_snippet(item.get("text", ""))
        parts.append(f"[Página {page} | tipo {kind}]\n{snippet}")

    answer = (
        f"Pergunta: {question}\n\n"
        "Com base nos trechos com melhor evidência encontrados no acervo:\n\n"
        f"{'\n\n'.join(parts)}"
    )

    if pages:
        answer += f"\n\nPáginas: {', '.join(str(p) for p in pages)}"

    return answer


def build_openai_answer(question: str, results: list[dict]) -> str:
    strong_results = best_evidence(results)
    chosen = strong_results if strong_results else results[:LOCAL_ANSWER_MAX_CHUNKS]

    if not chosen:
        return "Não encontrei evidência suficiente para responder."

    context = build_context(chosen)
    images = select_image_paths(chosen)

    content = [
        {
            "type": "input_text",
            "text": (
                "Responda usando apenas o contexto recuperado e as imagens anexadas quando forem úteis. "
                "Se faltar evidência, diga claramente que não encontrou base suficiente. "
                "Não invente listas, títulos ou nomes. "
                "No fim, liste as páginas usadas no formato Páginas: 12, 15.\n\n"
                f"Pergunta: {question}\n\n"
                f"Contexto recuperado:\n{context}"
            ),
        }
    ]

    for image_path in images:
        content.append({"type": "input_image", "image_url": image_to_data_url(image_path)})

    client = get_openai_client()
    response = client.responses.create(
        model=OPENAI_CHAT_MODEL,
        input=[{"role": "user", "content": content}],
    )
    return response.output_text.strip()


def answer_question(question: str) -> dict:
    results = retrieve(question)
    pages = pages_from_results(results)

    if ANSWER_MODE == "local":
        answer = build_local_answer(question, results)
    elif ANSWER_MODE == "openai":
        answer = build_openai_answer(question, results)
    else:
        raise ValueError(f"ANSWER_MODE inválido: {ANSWER_MODE}. Use 'local' ou 'openai'.")

    return {
        "answer": answer,
        "results": results,
        "pages": pages,
        "answer_mode": ANSWER_MODE,
    }