from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

BOOK_IMAGES_DIR = Path(
    os.getenv("BOOK_IMAGES_DIR", BASE_DIR / "data/raw/livro_paginas")
).resolve()

PAGES_JSON_DIR = Path(
    os.getenv("PAGES_JSON_DIR", BASE_DIR / "data/processed/pages_json")
).resolve()

OCR_DEBUG_DIR = Path(
    os.getenv("OCR_DEBUG_DIR", BASE_DIR / "data/processed/ocr_debug")
).resolve()

CHUNKS_FILE = Path(
    os.getenv("CHUNKS_FILE", BASE_DIR / "data/processed/chunks.jsonl")
).resolve()

CHROMA_DIR = Path(
    os.getenv("CHROMA_DIR", BASE_DIR / "vector_store/chroma")
).resolve()

CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "document_pages")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini").strip()
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", OPENAI_CHAT_MODEL).strip()
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()

TOP_K = int(os.getenv("TOP_K", "8"))
MAX_IMAGES_IN_ANSWER = int(os.getenv("MAX_IMAGES_IN_ANSWER", "2"))

OCR_BACKEND = os.getenv("OCR_BACKEND", "local").strip().lower()
OCR_LANG = os.getenv("OCR_LANG", "por").strip()
OCR_ENABLE_TESSERACT = os.getenv("OCR_ENABLE_TESSERACT", "1").strip() == "1"
OCR_ENABLE_PADDLE = os.getenv("OCR_ENABLE_PADDLE", "1").strip() == "1"
OCR_MIN_CONFIDENCE = int(os.getenv("OCR_MIN_CONFIDENCE", "35"))
OCR_REMOVE_REPEATED_WATERMARKS = os.getenv("OCR_REMOVE_REPEATED_WATERMARKS", "1").strip() == "1"
OCR_SAVE_DEBUG = os.getenv("OCR_SAVE_DEBUG", "1").strip() == "1"

EXTRACTION_MODE = os.getenv("EXTRACTION_MODE", "local").strip().lower()
EXTRACTION_LLM_REFINE = os.getenv("EXTRACTION_LLM_REFINE", "0").strip() == "1"

EMBEDDING_MODE = os.getenv("EMBEDDING_MODE", "local").strip().lower()
LOCAL_EMBEDDING_MODEL = os.getenv(
    "LOCAL_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
).strip()

INDEX_BATCH_SIZE = int(os.getenv("INDEX_BATCH_SIZE", "100"))

ANSWER_MODE = os.getenv("ANSWER_MODE", "local").strip().lower()
LOCAL_ANSWER_MAX_CHUNKS = int(os.getenv("LOCAL_ANSWER_MAX_CHUNKS", "6"))
MIN_LOCAL_EVIDENCE_SCORE = float(os.getenv("MIN_LOCAL_EVIDENCE_SCORE", "1.3"))
MIN_LOCAL_MATCHING_CHUNKS = int(os.getenv("MIN_LOCAL_MATCHING_CHUNKS", "1"))

HYBRID_VECTOR_TOP_K = int(os.getenv("HYBRID_VECTOR_TOP_K", "14"))
HYBRID_LEXICAL_TOP_K = int(os.getenv("HYBRID_LEXICAL_TOP_K", "14"))
HYBRID_FINAL_TOP_K = int(os.getenv("HYBRID_FINAL_TOP_K", "10"))

CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "900"))