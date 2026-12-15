# src/ingestion/schemas.py
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    paper_id: str = Field(..., description="Identificador único del paper (ej. 2401.12345)")
    title: str = Field(..., description="Título extraído del documento")
    section: str = Field(default="General", description="Jerarquía de encabezados Markdown")
    page_number: int = Field(..., ge=1, description="Número de página donde inicia el fragmento")
    chunk_index: int = Field(..., ge=0, description="Índice secuencial del chunk dentro del paper")


class DocumentChunk(BaseModel):
    content: str = Field(..., min_length=1, description="Texto en Markdown con LaTeX y tablas")
    metadata: ChunkMetadata
