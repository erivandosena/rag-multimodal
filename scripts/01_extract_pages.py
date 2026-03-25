from __future__ import annotations

import orjson
from tqdm import tqdm

from rag_livro.config import BOOK_IMAGES_DIR, PAGES_JSON_DIR
from rag_livro.extraction import extract_page


def main() -> None:
    if not BOOK_IMAGES_DIR.exists():
        raise SystemExit(f"Pasta de imagens não encontrada: {BOOK_IMAGES_DIR}")

    PAGES_JSON_DIR.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        [
            p for p in BOOK_IMAGES_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ]
    )

    if not image_files:
        raise SystemExit(f"Nenhuma imagem encontrada em: {BOOK_IMAGES_DIR}")

    for image_path in tqdm(image_files, desc="Extraindo páginas"):
        data = extract_page(image_path)
        output_path = PAGES_JSON_DIR / f"{image_path.stem}.json"
        output_path.write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))

    print(f"JSONs gerados em: {PAGES_JSON_DIR}")


if __name__ == "__main__":
    main()