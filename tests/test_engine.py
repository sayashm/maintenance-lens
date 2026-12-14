import os
from unittest.mock import patch

import pytest

from maintenance_lens.engine import QAEngine


MANUAL = "data/manuals/centrifugal_pump_manual.pdf"
QUESTION = "How often should the pump bearings be lubricated?"


def test_engine_uses_reader_margin_and_keeps_winning_source():
    with patch("maintenance_lens.engine.QAReader") as reader:
        engine = QAEngine(MANUAL)
    candidates = engine.retriever.retrieve(QUESTION)
    reader.return_value.answer_context.side_effect = [
        {"has_answer": True, "score_margin": 1, "answer": "first"},
        {"has_answer": True, "score_margin": 4, "answer": "second"},
        {"has_answer": False, "score_margin": None, "answer": ""},
    ]
    result = engine.ask(QUESTION)
    winner = candidates[1]
    assert result == {
        "answer": "second", "has_answer": True, "score_margin": 4,
        "chunk_id": winner["chunk_id"], "page_number": winner["page_number"],
        "source": winner["text"], "retrieval_score": winner["score"],
    }


def test_engine_without_candidates():
    with patch("maintenance_lens.engine.QAReader") as reader:
        engine = QAEngine(MANUAL)
        result = engine.ask("zzzz")
    reader.return_value.answer_context.assert_not_called()
    assert result["answer"] == "" and result["has_answer"] is False
    assert all(result[key] is None for key in ("source", "score_margin", "page_number", "chunk_id", "retrieval_score"))


@pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1", reason="requires model weights")
def test_pdf_to_cited_answer():
    engine = QAEngine(MANUAL)
    result = engine.ask(QUESTION, top_k=6)
    assert result["answer"] == "every 500 operating hours"
    assert result["page_number"] == 3
    assert result["answer"] in result["source"]
    assert not engine.ask("Who was the first president of the United States?")["has_answer"]
