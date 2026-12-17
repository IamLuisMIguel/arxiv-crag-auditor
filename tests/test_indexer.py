# tests/test_indexer.py
import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors
from qdrant_client import models

from src.config import Settings
from src.ingestion.indexer import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    HybridIndexer,
    build_point_struct,
    ensure_hybrid_collection,
    generate_chunk_id,
    load_processed_chunks,
)
from src.ingestion.schemas import ChunkMetadata, DocumentChunk


def _make_settings() -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="test-gemini-api-key-12345",
        gemini_model="gemini-2.5-flash",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dim=768,
        qdrant_url="http://localhost:6333",
        qdrant_collection_name="arxiv_papers",
    )


def _make_chunk(
    *,
    paper_id: str = "2401.12345",
    title: str = "Quantum Complexity",
    section: str = "Introduction",
    page_number: int = 1,
    chunk_index: int = 0,
    content: str = "Sample chunk with $$E = mc^2$$.",
) -> DocumentChunk:
    return DocumentChunk(
        content=content,
        metadata=ChunkMetadata(
            paper_id=paper_id,
            title=title,
            section=section,
            page_number=page_number,
            chunk_index=chunk_index,
        ),
    )


def _make_fake_genai_client(dim: int = 768) -> MagicMock:
    client = MagicMock()

    def _embed_content(*, model: str, contents: list[str], config: object) -> SimpleNamespace:
        embeddings = [SimpleNamespace(values=[float(i + 1)] * dim) for i in range(len(contents))]
        return SimpleNamespace(embeddings=embeddings)

    client.models.embed_content.side_effect = _embed_content
    return client


def _make_fake_sparse_model() -> MagicMock:
    model = MagicMock()

    def _embed(documents: list[str]) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(indices=[10 + idx, 20 + idx], values=[1.5, 0.75])
            for idx, _ in enumerate(documents)
        ]

    model.embed.side_effect = _embed
    return model


def test_generate_chunk_id_is_deterministic_uuid5():
    chunk_a1 = _make_chunk(paper_id="2401.00001", chunk_index=0, content="Same content")
    chunk_a2 = _make_chunk(paper_id="2401.00001", chunk_index=0, content="Same content")
    chunk_diff_index = _make_chunk(paper_id="2401.00001", chunk_index=1, content="Same content")
    chunk_diff_content = _make_chunk(paper_id="2401.00001", chunk_index=0, content="Other content")
    chunk_diff_paper = _make_chunk(paper_id="2401.00002", chunk_index=0, content="Same content")

    id_a1 = generate_chunk_id(chunk_a1)
    id_a2 = generate_chunk_id(chunk_a2)

    parsed_uuid = uuid.UUID(id_a1)
    assert parsed_uuid.version == 5
    assert id_a1 == id_a2
    assert id_a1 != generate_chunk_id(chunk_diff_index)
    assert id_a1 != generate_chunk_id(chunk_diff_content)
    assert id_a1 != generate_chunk_id(chunk_diff_paper)


def test_build_point_struct_has_named_vectors_and_full_payload():
    chunk = _make_chunk(
        paper_id="1111.2845",
        title="Natural Complexity",
        section="Abstract",
        page_number=2,
        chunk_index=3,
        content="Depth quantifies parallel computation.",
    )
    dense = [0.1] * 768
    sparse = models.SparseVector(indices=[1, 5, 9], values=[0.8, 0.4, 0.2])

    point = build_point_struct(chunk, dense, sparse)

    assert isinstance(point, models.PointStruct)
    assert point.id == generate_chunk_id(chunk)
    assert isinstance(point.vector, dict)
    assert point.vector[DENSE_VECTOR_NAME] == dense
    assert point.vector[SPARSE_VECTOR_NAME] == sparse
    assert point.payload == {
        "content": "Depth quantifies parallel computation.",
        "paper_id": "1111.2845",
        "title": "Natural Complexity",
        "section": "Abstract",
        "page_number": 2,
        "chunk_index": 3,
    }


def test_ensure_hybrid_collection_is_idempotent():
    qdrant = MagicMock()
    qdrant.collection_exists.side_effect = [False, True]

    created_first = ensure_hybrid_collection(qdrant, "arxiv_papers", 768)
    created_second = ensure_hybrid_collection(qdrant, "arxiv_papers", 768)

    assert created_first is True
    assert created_second is False
    qdrant.create_collection.assert_called_once()

    call_kwargs = qdrant.create_collection.call_args.kwargs
    assert call_kwargs["collection_name"] == "arxiv_papers"
    assert call_kwargs["vectors_config"] == {
        DENSE_VECTOR_NAME: models.VectorParams(size=768, distance=models.Distance.COSINE),
    }
    assert call_kwargs["sparse_vectors_config"] == {
        SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF),
    }


def test_index_chunks_batches_embeddings_and_upserts():
    settings = _make_settings()
    qdrant = MagicMock()
    qdrant.collection_exists.return_value = False
    genai_client = _make_fake_genai_client(dim=settings.embedding_dim)
    sparse_model = _make_fake_sparse_model()

    indexer = HybridIndexer(
        settings=settings,
        qdrant_client=qdrant,
        genai_client=genai_client,
        sparse_model=sparse_model,
    )
    chunks = [_make_chunk(chunk_index=i, content=f"Chunk text {i}") for i in range(5)]

    indexed_total = indexer.index_chunks(chunks, batch_size=2)

    assert indexed_total == 5
    assert genai_client.models.embed_content.call_count == 3
    assert sparse_model.embed.call_count == 3
    assert qdrant.upsert.call_count == 3

    upsert_sizes = [len(call.kwargs["points"]) for call in qdrant.upsert.call_args_list]
    assert upsert_sizes == [2, 2, 1]

    first_embed_call = genai_client.models.embed_content.call_args_list[0].kwargs
    assert first_embed_call["model"] == "gemini-embedding-001"
    assert first_embed_call["config"].output_dimensionality == 768
    assert first_embed_call["contents"] == ["Chunk text 0", "Chunk text 1"]


def test_embed_dense_batch_retries_on_transient_rate_limit():
    settings = _make_settings()
    genai_client = MagicMock()
    rate_limit_error = genai_errors.ClientError(429, {"error": {"message": "Rate limit"}})
    success_response = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.25] * settings.embedding_dim)]
    )
    genai_client.models.embed_content.side_effect = [rate_limit_error, success_response]

    indexer = HybridIndexer(
        settings=settings,
        qdrant_client=MagicMock(),
        genai_client=genai_client,
        sparse_model=_make_fake_sparse_model(),
        max_retries=2,
        retry_base_delay=0.5,
    )

    with patch("src.ingestion.indexer.time.sleep") as mock_sleep:
        vectors = indexer.embed_dense_batch(["quantum entanglement"])

    assert len(vectors) == 1
    assert len(vectors[0]) == settings.embedding_dim
    assert genai_client.models.embed_content.call_count == 2
    mock_sleep.assert_called_once_with(0.5)


def test_hybrid_search_uses_rrf_prefetch():
    settings = _make_settings()
    qdrant = MagicMock()
    expected_point = models.ScoredPoint(
        id=str(uuid.uuid5(uuid.NAMESPACE_DNS, "seed")),
        version=1,
        score=0.95,
        payload={"paper_id": "1111.2845", "content": "Parallel depth"},
    )
    qdrant.query_points.return_value = SimpleNamespace(points=[expected_point])

    indexer = HybridIndexer(
        settings=settings,
        qdrant_client=qdrant,
        genai_client=_make_fake_genai_client(dim=settings.embedding_dim),
        sparse_model=_make_fake_sparse_model(),
    )

    results = indexer.hybrid_search("parallel depth complexity", limit=3, prefetch_limit=15)

    assert results == [expected_point]
    qdrant.query_points.assert_called_once()
    kwargs = qdrant.query_points.call_args.kwargs
    assert kwargs["collection_name"] == "arxiv_papers"
    assert kwargs["limit"] == 3
    assert kwargs["query"] == models.FusionQuery(fusion=models.Fusion.RRF)
    assert len(kwargs["prefetch"]) == 2
    assert kwargs["prefetch"][0].using == DENSE_VECTOR_NAME
    assert kwargs["prefetch"][0].limit == 15
    assert kwargs["prefetch"][1].using == SPARSE_VECTOR_NAME
    assert kwargs["prefetch"][1].limit == 15


def test_load_processed_chunks_reads_sorted_json_files(tmp_path):
    chunk_payload = [
        {
            "content": "First chunk",
            "metadata": {
                "paper_id": "2401.00001",
                "title": "Paper A",
                "section": "Intro",
                "page_number": 1,
                "chunk_index": 0,
            },
        }
    ]
    (tmp_path / "2401.00001_chunks.json").write_text(json.dumps(chunk_payload), encoding="utf-8")
    (tmp_path / "ignored.json").write_text("{}", encoding="utf-8")

    chunks = load_processed_chunks(tmp_path)

    assert len(chunks) == 1
    assert chunks[0].metadata.paper_id == "2401.00001"
    assert chunks[0].content == "First chunk"
