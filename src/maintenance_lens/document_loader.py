from pathlib import Path

from pypdf import PdfReader


def load_pdf(file_path: str | Path) -> list[dict]:
    """Extract page text in reading order with one-based PDF page numbers."""
    reader = PdfReader(file_path)
    return [
        {"page_number": number, "text": page.extract_text()}
        for number, page in enumerate(reader.pages, start=1)
    ]
