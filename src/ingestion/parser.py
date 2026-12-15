# src/ingestion/parser.py
import re
from dataclasses import dataclass
from pathlib import Path

from docling.document_converter import DocumentConverter

PAGE_BREAK_TOKEN = "<!-- PAGE_BREAK -->"


@dataclass
class ParsedPaper:
    paper_id: str
    title: str
    markdown_with_pages: str
    total_pages: int


class ScientificPDFParser:
    def __init__(self) -> None:
        # DocumentConverter activa OCR, extracción de tablas y fórmulas por defecto
        self.converter = DocumentConverter()

    def parse(self, pdf_path: Path) -> ParsedPaper:
        if not pdf_path.exists():
            raise FileNotFoundError(f"No se encontró el PDF: {pdf_path}")

        paper_id = pdf_path.stem
        result = self.converter.convert(pdf_path)
        doc = result.document

        markdown_text = doc.export_to_markdown(page_break_placeholder=f"\n\n{PAGE_BREAK_TOKEN}\n\n")

        title = self._extract_title(markdown_text, fallback=paper_id)
        total_pages = len(doc.pages) if doc.pages else 1

        return ParsedPaper(
            paper_id=paper_id,
            title=title,
            markdown_with_pages=markdown_text,
            total_pages=total_pages,
        )

    @staticmethod
    def _extract_title(markdown_text: str, fallback: str) -> str:
        for line in markdown_text.splitlines():
            clean = line.strip()
            if clean.startswith("#"):
                return re.sub(r"^#+\s*", "", clean).strip()
        return fallback
