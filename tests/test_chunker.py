# tests/test_chunker.py
from src.ingestion.chunker import HierarchicalChunker
from src.ingestion.parser import PAGE_BREAK_TOKEN, ParsedPaper


def test_hierarchical_chunker_preserves_sections_and_pages():
    sample_md = (
        f"# Quantum Entanglement Study\n\n## Abstract\nWe study Bell states.\n"
        f"{PAGE_BREAK_TOKEN}\n"
        f"## Methodology\nThe Hamiltonian is $$H = \\sum_i \\sigma_i^z$$.\n"
    )
    parsed = ParsedPaper(
        paper_id="2401.00001",
        title="Quantum Entanglement Study",
        markdown_with_pages=sample_md,
        total_pages=2,
    )

    chunker = HierarchicalChunker(chunk_size=500, overlap_ratio=0.15)
    chunks = chunker.chunk_paper(parsed)

    assert len(chunks) >= 2
    assert chunks[0].metadata.page_number == 1
    assert "Abstract" in chunks[0].metadata.section
    assert chunks[-1].metadata.page_number == 2
    assert "Methodology" in chunks[-1].metadata.section
    assert "$$H = \\sum_i \\sigma_i^z$$" in chunks[-1].content
