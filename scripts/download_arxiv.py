# scripts/download_arxiv.py
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

RAW_DIR = Path("data/raw")
ARXIV_API_URL = "http://export.arxiv.org/api/query"

# Consultas orientadas a papers con alta densidad de ecuaciones y tablas
QUERIES = [
    "cat:quant-ph AND ti:quantum",
    "cat:cs.CL AND ti:transformer",
    "cat:cond-mat.stat-mech AND ti:complex",
]


def download_papers(papers_per_query: int = 6) -> None:
    """
    Descarga papers de arXiv.

    Args:
        papers_per_query: Cantidad de papers a descargar por consulta

    """

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "arxiv-crag-auditor/0.1"}

    with httpx.Client(timeout=30.0, headers=headers, follow_redirects=True) as client:
        for query in QUERIES:
            params = {
                "search_query": query,
                "start": 0,
                "max_results": papers_per_query,
                "sortBy": "relevance",
            }
            resp = client.get(ARXIV_API_URL, params=params)
            resp.raise_for_status()

            root = ET.fromstring(resp.text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}

            for entry in root.findall("atom:entry", ns):
                id_url = entry.find("atom:id", ns).text.strip()
                # Extraer ID limpio (ej. 2401.12345v1 -> 2401.12345 o quant-ph/0701088v1 -> quant-ph/0701088)
                arxiv_id = id_url.split("/abs/")[-1].split("v")[0]
                safe_filename = arxiv_id.replace("/", "_")
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                dest = RAW_DIR / f"{safe_filename}.pdf"

                if dest.exists():
                    continue

                print(f"Descargando {arxiv_id}...")
                pdf_resp = client.get(pdf_url)
                if pdf_resp.status_code == 200:
                    dest.write_bytes(pdf_resp.content)
                # Respetar rate limit de arXiv (1 req / 3s)
                time.sleep(3)


if __name__ == "__main__":
    download_papers()
