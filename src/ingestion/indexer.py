# src/ingestion/indexer.py
from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
from fastembed import SparseTextEmbedding
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from qdrant_client import QdrantClient, models

from src.config import Settings, get_settings
from src.ingestion.schemas import DocumentChunk

logger = logging.getLogger(__name__)

DEFAULT_SPARSE_MODEL = "Qdrant/bm25"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def generate_chunk_id(chunk: DocumentChunk) -> str:
    """Genera un UUIDv5 determinístico para evitar duplicados al reindexar."""
    content_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
    seed = f"{chunk.metadata.paper_id}:{chunk.metadata.chunk_index}:{content_hash}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, seed))


def build_point_payload(chunk: DocumentChunk) -> dict[str, Any]:
    """Construye el payload del punto alineado con el schema DocumentChunk."""
    return {
        "content": chunk.content,
        "paper_id": chunk.metadata.paper_id,
        "title": chunk.metadata.title,
        "section": chunk.metadata.section,
        "page_number": chunk.metadata.page_number,
        "chunk_index": chunk.metadata.chunk_index,
    }


def build_point_struct(
    chunk: DocumentChunk,
    dense_vector: list[float],
    sparse_vector: models.SparseVector,
) -> models.PointStruct:
    """Construye un PointStruct híbrido con vectores densos, dispersos y payload."""
    return models.PointStruct(
        id=generate_chunk_id(chunk),
        vector={
            DENSE_VECTOR_NAME: dense_vector,
            SPARSE_VECTOR_NAME: sparse_vector,
        },
        payload=build_point_payload(chunk),
    )


def iter_batches[T](items: Sequence[T], batch_size: int) -> Iterator[Sequence[T]]:
    """Divide una secuencia en lotes de tamaño fijo."""
    if batch_size < 1:
        raise ValueError("batch_size debe ser mayor o igual a 1.")
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def load_chunks_from_file(json_path: Path) -> list[DocumentChunk]:
    """Carga y valida los chunks de un archivo JSON generado por el pipeline."""
    raw_items = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"Se esperaba una lista de chunks en {json_path}.")
    return [DocumentChunk.model_validate(item) for item in raw_items]


def load_processed_chunks(processed_dir: Path) -> list[DocumentChunk]:
    """Carga todos los archivos *_chunks.json de un directorio procesado."""
    if not processed_dir.exists():
        raise FileNotFoundError(f"No existe el directorio procesado: {processed_dir}")

    chunks: list[DocumentChunk] = []
    for json_path in sorted(processed_dir.glob("*_chunks.json")):
        chunks.extend(load_chunks_from_file(json_path))
    return chunks


def ensure_hybrid_collection(
    client: QdrantClient,
    collection_name: str,
    embedding_dim: int,
) -> bool:
    """Crea la colección híbrida (dense + sparse IDF) si aún no existe.

    Retorna True si la colección fue creada y False si ya existía.
    """
    if client.collection_exists(collection_name):
        logger.info("La colección '%s' ya existe en Qdrant.", collection_name)
        return False

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=embedding_dim,
                distance=models.Distance.COSINE,
            ),
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            ),
        },
    )
    logger.info(
        "Colección híbrida '%s' creada (dense=%d COSINE, sparse=BM25/IDF).",
        collection_name,
        embedding_dim,
    )
    return True


def _is_transient_genai_error(exc: Exception) -> bool:
    """Determina si un error del SDK de Gemini amerita reintento."""
    if isinstance(exc, (httpx.TimeoutException, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        return exc.code in TRANSIENT_HTTP_STATUS_CODES
    return False


class HybridIndexer:
    """Indexador híbrido en Qdrant con embeddings densos (Gemini) y dispersos (BM25)."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        qdrant_client: QdrantClient | None = None,
        genai_client: genai.Client | None = None,
        sparse_model: SparseTextEmbedding | None = None,
        sparse_model_name: str = DEFAULT_SPARSE_MODEL,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
    ) -> None:
        self.settings = settings or get_settings()
        self._qdrant_client = qdrant_client
        self._owns_qdrant_client = qdrant_client is None
        self._genai_client = genai_client
        self._sparse_model = sparse_model
        self.sparse_model_name = sparse_model_name
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = max(0.0, retry_base_delay)

    def _get_qdrant_client(self) -> QdrantClient:
        if self._qdrant_client is None:
            self._qdrant_client = QdrantClient(url=self.settings.qdrant_url)
        return self._qdrant_client

    def _get_genai_client(self) -> genai.Client:
        if self._genai_client is None:
            self._genai_client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._genai_client

    def _get_sparse_model(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            logger.info("Cargando modelo disperso local '%s'...", self.sparse_model_name)
            self._sparse_model = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse_model

    def close(self) -> None:
        """Cierra el cliente Qdrant si fue instanciado internamente."""
        if self._owns_qdrant_client and self._qdrant_client is not None:
            self._qdrant_client.close()
            self._qdrant_client = None

    def ensure_collection(self) -> bool:
        """Asegura de forma idempotente que la colección híbrida exista."""
        return ensure_hybrid_collection(
            client=self._get_qdrant_client(),
            collection_name=self.settings.qdrant_collection_name,
            embedding_dim=self.settings.embedding_dim,
        )

    def embed_dense_batch(
        self,
        texts: list[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Genera embeddings densos con Gemini en lote y reintentos ante fallos transitorios."""
        if not texts:
            return []

        client = self._get_genai_client()
        config = genai_types.EmbedContentConfig(
            output_dimensionality=self.settings.embedding_dim,
            task_type=task_type,
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self.settings.gemini_embedding_model,
                    contents=texts,
                    config=config,
                )
                embeddings = response.embeddings or []
                if len(embeddings) != len(texts):
                    raise RuntimeError(
                        f"Gemini devolvió {len(embeddings)} embeddings para {len(texts)} textos."
                    )
                vectors: list[list[float]] = []
                for item in embeddings:
                    if not item.values:
                        raise RuntimeError("Gemini devolvió un embedding vacío.")
                    vectors.append([float(v) for v in item.values])
                return vectors
            except Exception as exc:
                last_exc = exc
                if not _is_transient_genai_error(exc) or attempt >= self.max_retries:
                    raise
                delay = self.retry_base_delay * (2**attempt)
                logger.warning(
                    "Error transitorio al generar embeddings con Gemini (%s). "
                    "Reintento %d/%d en %.1fs...",
                    exc,
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError("Fallo inesperado al generar embeddings con Gemini.") from last_exc

    def embed_sparse_batch(self, texts: list[str]) -> list[models.SparseVector]:
        """Genera embeddings dispersos BM25 locales con fastembed."""
        if not texts:
            return []

        model = self._get_sparse_model()
        sparse_embeddings = list(model.embed(texts))
        if len(sparse_embeddings) != len(texts):
            raise RuntimeError(
                f"fastembed devolvió {len(sparse_embeddings)} vectores para {len(texts)} textos."
            )

        return [
            models.SparseVector(
                indices=[int(idx) for idx in emb.indices],
                values=[float(val) for val in emb.values],
            )
            for emb in sparse_embeddings
        ]

    def index_chunks(self, chunks: Sequence[DocumentChunk], *, batch_size: int = 32) -> int:
        """Genera embeddings híbridos por lotes y realiza upsert idempotente en Qdrant."""
        if batch_size < 1:
            raise ValueError("batch_size debe ser mayor o igual a 1.")
        if not chunks:
            logger.info("No hay chunks para indexar.")
            return 0

        self.ensure_collection()
        qdrant = self._get_qdrant_client()
        total_chunks = len(chunks)
        total_batches = (total_chunks + batch_size - 1) // batch_size
        indexed_count = 0

        for batch_idx, batch in enumerate(iter_batches(chunks, batch_size), start=1):
            texts = [chunk.content for chunk in batch]
            logger.info(
                "Indexando lote %d/%d (%d chunks)...",
                batch_idx,
                total_batches,
                len(batch),
            )
            dense_vectors = self.embed_dense_batch(texts, task_type="RETRIEVAL_DOCUMENT")
            sparse_vectors = self.embed_sparse_batch(texts)

            points = [
                build_point_struct(chunk, dense_vec, sparse_vec)
                for chunk, dense_vec, sparse_vec in zip(
                    batch, dense_vectors, sparse_vectors, strict=True
                )
            ]

            qdrant.upsert(
                collection_name=self.settings.qdrant_collection_name,
                points=points,
                wait=True,
            )
            indexed_count += len(points)

        logger.info(
            "Indexación completada: %d chunks en '%s'.",
            indexed_count,
            self.settings.qdrant_collection_name,
        )
        return indexed_count

    def hybrid_search(
        self,
        query: str,
        *,
        limit: int = 5,
        prefetch_limit: int = 20,
    ) -> list[models.ScoredPoint]:
        """Ejecuta una búsqueda híbrida (dense + sparse) fusionada con RRF."""
        if not query.strip():
            raise ValueError("La consulta no puede estar vacía.")

        dense_query = self.embed_dense_batch([query], task_type="RETRIEVAL_QUERY")[0]
        sparse_query = self.embed_sparse_batch([query])[0]

        response = self._get_qdrant_client().query_points(
            collection_name=self.settings.qdrant_collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using=DENSE_VECTOR_NAME,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using=SPARSE_VECTOR_NAME,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return list(response.points)
