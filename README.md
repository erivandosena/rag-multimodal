# Projeto RAG local com LLM


### Como usar
Opção 1 — totalmente local
```.env
EXTRACTION_MODE=local
EXTRACTION_LLM_REFINE=0
EMBEDDING_MODE=local
ANSWER_MODE=local
```

Opção 2 — OCR local + LLM refinando estrutura
```.env
EXTRACTION_MODE=local
EXTRACTION_LLM_REFINE=1
EMBEDDING_MODE=local
ANSWER_MODE=openai
```

Opção 3 — LLM analisando a página diretamente
```.env
EXTRACTION_MODE=llm
EMBEDDING_MODE=openai
ANSWER_MODE=openai
```

---

### Instalação local

```sh
pip install -r requirements.txt
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-por
```

### Execução

```sh
rm -rf data/processed/pages_json
rm -rf data/processed/ocr_debug
rm -f data/processed/chunks.jsonl
rm -rf vector_store/chroma

PYTHONPATH=. python scripts/01_extract_pages.py
PYTHONPATH=. python scripts/02_build_chunks.py
PYTHONPATH=. python scripts/03_index_chroma.py
PYTHONPATH=. python scripts/04_chat_cli.py
```

### Para Streamlit:
```sh
PYTHONPATH=. python -m streamlit run app/main.py --server.headless true
```