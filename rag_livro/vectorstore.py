from __future__ import annotations

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from sentence_transformers import SentenceTransformer

from rag_livro.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    EMBEDDING_MODE,
    LOCAL_EMBEDDING_MODEL,
    OPENAI_API_KEY,
    OPENAI_EMBEDDING_MODEL,
)


class LocalEmbeddingFunction:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts):
        model = self._get_model()
        embeddings = model.encode(list(texts), normalize_embeddings=True)
        return embeddings.tolist()

    def __call__(self, input):
        return self._encode(input)

    def embed_documents(self, documents):
        return self._encode(documents)

    def embed_query(self, input):
        if isinstance(input, str):
            return self._encode([input])
        return self._encode(input)

    def name(self) -> str:
        return f"sentence_transformers::{self.model_name}"


def get_client() -> chromadb.PersistentClient:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_embedding_function():
    if EMBEDDING_MODE == "openai":
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY não configurada para EMBEDDING_MODE=openai")
        return OpenAIEmbeddingFunction(
            api_key=OPENAI_API_KEY,
            model_name=OPENAI_EMBEDDING_MODEL,
        )

    if EMBEDDING_MODE == "local":
        return LocalEmbeddingFunction(LOCAL_EMBEDDING_MODEL)

    raise ValueError(f"EMBEDDING_MODE inválido: {EMBEDDING_MODE}. Use 'openai' ou 'local'.")


def get_collection():
    client = get_client()
    embedding_function = get_embedding_function()
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )