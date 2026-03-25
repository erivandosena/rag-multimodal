from __future__ import annotations

import orjson
from tqdm import tqdm

from rag_livro.chunking import make_chunks
from rag_livro.config import CHUNKS_FILE, PAGES_JSON_DIR


def main() -> None:
    if not PAGES_JSON_DIR.exists():
        raise SystemExit(f"Pasta de páginas JSON não encontrada: {PAGES_JSON_DIR}")

    json_files = sorted(
        [p for p in PAGES_JSON_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".json"]
    )

    if not json_files:
        raise SystemExit(f"Nenhum JSON de página encontrado em: {PAGES_JSON_DIR}")

    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)

    total_chunks = 0

    with CHUNKS_FILE.open("wb") as out:
        for json_path in tqdm(json_files, desc="Gerando chunks"):
            page_data = orjson.loads(json_path.read_bytes())
            chunks = make_chunks(page_data)

            for chunk in chunks:
                out.write(orjson.dumps(chunk))
                out.write(b"\n")

            total_chunks += len(chunks)

    print(f"Chunks gerados: {total_chunks}")
    print(f"Arquivo salvo em: {CHUNKS_FILE}")


if __name__ == "__main__":
    main()