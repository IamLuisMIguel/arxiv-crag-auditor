# src/ingestion/chunker.py
import re

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from src.ingestion.parser import PAGE_BREAK_TOKEN, ParsedPaper
from src.ingestion.schemas import ChunkMetadata, DocumentChunk


class HierarchicalChunker:
    def __init__(self, chunk_size: int = 1200, overlap_ratio: float = 0.15) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = int(chunk_size * overlap_ratio)

        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ],
            strip_headers=False,
        )

        # Separadores pensados para no partir bloques matemáticos $$...$$ ni tablas
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n$$\n", "\n\n", "\n", ". ", " ", ""],
        )

    def chunk_paper(self, parsed: ParsedPaper) -> list[DocumentChunk]:
        # Pre-etiquetar cada página con un marcador numérico oculto [[PAGE:N]]
        tagged_markdown = self._tag_page_numbers(parsed.markdown_with_pages)

        # Nivel 1: División semántica por encabezados
        header_docs = self.header_splitter.split_text(tagged_markdown)

        final_chunks: list[DocumentChunk] = []
        current_page = 1
        chunk_idx = 0

        for doc in header_docs:
            section_path = self._build_section_label(doc.metadata)
            # Nivel 2: Subdivisión de bloques extensos con 15% de overlap
            sub_texts = self.text_splitter.split_text(doc.page_content)

            for raw_text in sub_texts:
                page_markers = re.findall(r"\[\[PAGE:(\d+)\]\]", raw_text)
                if page_markers:
                    # La página donde inicia el fragmento es la primera marca o la activa
                    first_marker_pos = raw_text.find("[[PAGE:")
                    if first_marker_pos == 0:
                        current_page = int(page_markers[0])

                clean_text = re.sub(r"\[\[PAGE:\d+\]\]\s*", "", raw_text).strip()

                # Si había marcadores internos, actualizar current_page para el siguiente chunk
                if page_markers:
                    current_page_after = int(page_markers[-1])
                else:
                    current_page_after = current_page

                if not clean_text:
                    current_page = current_page_after
                    continue

                final_chunks.append(
                    DocumentChunk(
                        content=clean_text,
                        metadata=ChunkMetadata(
                            paper_id=parsed.paper_id,
                            title=parsed.title,
                            section=section_path,
                            page_number=current_page,
                            chunk_index=chunk_idx,
                        ),
                    )
                )
                chunk_idx += 1
                current_page = current_page_after

        return final_chunks

    @staticmethod
    def _tag_page_numbers(markdown_with_breaks: str) -> str:
        pages = markdown_with_breaks.split(PAGE_BREAK_TOKEN)
        tagged_parts = [
            f"[[PAGE:{idx}]]\n{page_content.strip()}"
            for idx, page_content in enumerate(pages, start=1)
        ]
        return "\n\n".join(tagged_parts)

    @staticmethod
    def _build_section_label(header_meta: dict[str, str]) -> str:
        parts = [
            header_meta[k].strip()
            for k in ("h1", "h2", "h3")
            if k in header_meta and header_meta[k].strip()
        ]
        return " > ".join(parts) if parts else "Introduction / General"
