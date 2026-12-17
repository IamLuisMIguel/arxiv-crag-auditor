# scripts/index_papers.py
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Indexa chunks procesados en Qdrant (dense + sparse BM25) y valida con RRF."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directorio con archivos *_chunks.json (default: data/processed).",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Archivo *_chunks.json específico a indexar.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Tamaño de lote para embeddings y upsert (default: 32).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Consulta opcional para validar búsqueda híbrida RRF en Qdrant.",
    )
    parser.add_argument(
        "--query-only",
        action="store_true",
        help="Ejecuta únicamente la búsqueda híbrida (--query) sin reindexar.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Número máximo de resultados para la búsqueda híbrida (default: 5).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.query_only and not args.query:
        print("Error: --query-only requiere especificar --query.", file=sys.stderr)
        sys.exit(2)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import get_settings
    from src.ingestion.indexer import (
        HybridIndexer,
        load_chunks_from_file,
        load_processed_chunks,
    )

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    indexer = HybridIndexer(settings=settings)
    try:
        if not args.query_only:
            chunks = (
                load_chunks_from_file(args.file)
                if args.file is not None
                else load_processed_chunks(args.processed_dir)
            )
            if not chunks:
                print("No se encontraron chunks procesados para indexar.")
                sys.exit(1)

            total = indexer.index_chunks(chunks, batch_size=args.batch_size)
            print(f"Indexados {total} chunks en la colección '{settings.qdrant_collection_name}'.")

        if args.query:
            results = indexer.hybrid_search(args.query, limit=args.limit)
            print(f"\nTop {len(results)} resultados híbridos (RRF) para: {args.query!r}")
            for rank, point in enumerate(results, start=1):
                payload = point.payload or {}
                snippet = str(payload.get("content", "")).replace("\n", " ")[:160]
                print(
                    f"{rank}. [score={point.score:.4f}] "
                    f"paper={payload.get('paper_id')} "
                    f"pág={payload.get('page_number')} "
                    f"sección={payload.get('section')!r}\n"
                    f"   {snippet}..."
                )
    finally:
        indexer.close()


if __name__ == "__main__":
    main()
