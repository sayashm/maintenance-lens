from maintenance_lens.document_loader import load_pdf
import pytest
from pypdf import PdfWriter
from pypdf.errors import PdfReadError

@pytest.fixture(scope="module")
def pages():
    return load_pdf(
        "data/manuals/centrifugal_pump_manual.pdf"
    )
    
def test_load_pdf_page_count(pages):
    assert len(pages) == 5

def test_load_pdf_page_numbers(pages):
    assert [page["page_number"]for page in pages] == [1, 2, 3, 4, 5]

def test_load_pdf_pages_type(pages):
    assert all(isinstance(page["text"], str) for page in pages)

def test_load_pdf_pages_not_empty(pages):
    assert all(page["text"].strip() for page in pages)


def test_load_pdf_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "not_found.pdf")


def test_load_pdf_corrupted_file(tmp_path):
    file_path = tmp_path / "corrupted.pdf"
    file_path.write_text("Hello World")

    with pytest.raises(PdfReadError):
        load_pdf(file_path)


def test_load_pdf_empty_page(tmp_path):
    file_path = tmp_path / "empty.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(file_path)

    pages = load_pdf(file_path)

    assert pages == [{"page_number": 1, "text": ""}]