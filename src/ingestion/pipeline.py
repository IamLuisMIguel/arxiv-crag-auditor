# src/ingestion/pipeline.py
import json
import sys
from pathlib import Path

from src.ingestion.chunker import HierarchicalChunker
from src.ingestion.parser import ScientificPDFParser


def process_single_pdf(pdf_path: Path, output_dir: Path) -> Path:
    parser = ScientificPDFParser()
    chunker = HierarchicalChunker(chunk_size=1200, overlap_ratio=0.15)

    print(f"[1/2] Parseando PDF con Docling: {pdf_path.name}...")
    parsed = parser.parse(pdf_path)

    print(f"[2/2] Generando chunks jerárquicos ({parsed.total_pages} páginas)...")
    chunks = chunker.chunk_paper(parsed)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{parsed.paper_id}_chunks.json"

    payload = [chunk.model_dump() for chunk in chunks]
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Completado: {len(chunks)} chunks guardados en {out_file}")
    return out_file


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")

    if len(sys.argv) > 1:
        target_pdf = Path(sys.argv[1])
        process_single_pdf(target_pdf, processed_dir)
    else:
        pdfs = sorted(raw_dir.glob("*.pdf"))
        if not pdfs:
            print("No hay PDFs en data/raw/. Ejecuta scripts/download_arxiv.py primero.")
            sys.exit(1)
        for pdf in pdfs:
            process_single_pdf(pdf, processed_dir)
