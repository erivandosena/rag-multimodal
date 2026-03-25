from __future__ import annotations

import json

from rag_livro.config import CHUNKS_FILE, INDEX_BATCH_SIZE
from rag_livro.vectorstore import get_collection


def batched(items, size: int):
    bucket = []
    for item in items:
        bucket.append(item)
        if len(bucket) >= size:
            yield bucket
            bucket = []
    if bucket:
        yield bucket


def main() -> None:
    if not CHUNKS_FILE.exists():
        raise SystemExit(f"Arquivo de chunks não encontrado: {CHUNKS_FILE}")

    records = []
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise SystemExit("Nenhum chunk para indexar")

    collection = get_collection()

    total = 0
    for batch in batched(records, INDEX_BATCH_SIZE):
        collection.upsert(
            ids=[item["chunk_id"] for item in batch],
            documents=[item["text"] for item in batch],
            metadatas=[
                {
                    "page": item["page"],
                    "kind": item["kind"],
                    "image_path": item["image_path"],
                    "page_title": item.get("page_title", ""),
                    "document_markers": ", ".join(item.get("document_markers", []) or []),
                    "document_labels": ", ".join(item.get("document_labels", []) or []),
                    "page_type": item.get("page_type", ""),
                }
                for item in batch
            ],
        )
        total += len(batch)
        print(f"Indexados: {total}/{len(records)}")

    print(f"Chunks indexados: {len(records)}")


if __name__ == "__main__":
    main()