from unittest.mock import patch

from app import ask_document, format_evidence


def test_format_evidence_highlights_answer():
    result = format_evidence(
        "Inspect the pump. Lubricate every 500 hours. Check the motor.",
        "every 500 hours",
    )

    assert "<mark" in result
    assert "every 500 hours</mark>" in result
    assert "Inspect the pump." not in result
    assert "Check the motor." not in result


def test_format_evidence_escapes_html():
    result = format_evidence(
        "<script>alert(1)</script>",
        "",
    )

    assert "<script>" not in result


def test_format_evidence_missing_answer():
    assert format_evidence("Pump inspection.", "motor") == (
        "Pump inspection."
    )


def test_missing_pdf():
    result = ask_document(None, "What is the interval?")

    assert result == ("Please upload a PDF.", "", "", "")


def test_empty_question():
    result = ask_document("manual.pdf", "   ")

    assert result == ("Please enter a question.", "", "", "")


@patch("app.get_engine")
def test_successful_answer(mock_engine):
    mock_engine.return_value.ask.return_value = {
        "has_answer": True,
        "answer": "500 hours",
        "page_number": 3,
        "source": "Lubricate every 500 hours.",
    }

    answer, page, evidence, source = ask_document(
        "manual.pdf", "When?"
    )

    assert answer == "500 hours"
    assert page == "3"
    assert "500 hours</mark>" in evidence
    assert source == "Lubricate every 500 hours."


@patch("app.get_engine")
def test_no_answer(mock_engine):
    mock_engine.return_value.ask.return_value = {
        "has_answer": False,
    }

    assert ask_document("manual.pdf", "When?") == (
        "No reliable answer found.", "", "", ""
    )


@patch("app.get_engine")
def test_document_error(mock_engine):
    mock_engine.side_effect = ValueError("Invalid PDF")

    assert ask_document("manual.pdf", "When?") == (
        "Unable to process the document or question.",
        "",
        "",
        "",
    )