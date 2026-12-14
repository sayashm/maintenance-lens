import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from maintenance_lens.document_loader import load_pdf
from maintenance_lens.evaluation import evaluate, score_question, summarize


@pytest.fixture
def item():
    return {
        "id": "q1", "question": "When?", "category": "direct",
        "document": "manual.pdf", "answers": ["500 hours", "every 500 hours"],
        "has_answer": True, "page_number": 3,
    }


@pytest.fixture
def engine():
    engine = Mock()
    engine.ask.return_value = {"answer": "500 hours", "has_answer": True, "page_number": 3}
    engine.retriever.retrieve.return_value = [{"page_number": p} for p in (1, 1, 3, 4)]
    return engine


def test_measurement_and_ranks(item, engine):
    with patch("maintenance_lens.evaluation.perf_counter", side_effect=[1, 1.025]):
        row = score_question(engine, item)
    engine.ask.assert_called_once_with("When?")
    engine.retriever.retrieve.assert_called_once_with("When?", top_k=5)
    assert row["latency_ms"] == pytest.approx(25)
    assert row["exact_match"] == row["token_f1"] == 1
    assert [row[f"page_recall@{k}"] for k in (1, 3, 5)] == [0, 1, 1]


def test_multiple_reference_pages(item, engine):
    del item["page_number"]
    row = score_question(engine, dict(item, page_numbers=[3, 4]))
    assert row["page_recall@3"] == 0.5
    assert row["page_recall@5"] == 1


def test_abstention_and_denominators(item, engine):
    negative = dict(item, category="unanswerable", answers=[], has_answer=False, page_number=None)
    good = score_question(engine, item)
    engine.ask.return_value = {"answer": "!", "has_answer": True, "page_number": 2}
    false_answer = score_question(engine, negative)
    engine.ask.return_value = {"answer": "", "has_answer": False, "page_number": None}
    missed = score_question(engine, item)
    rejected = score_question(engine, negative)
    ambiguous = score_question(engine, dict(negative, category="ambiguous"))
    for row in (good, missed, rejected, false_answer):
        row["latency_ms"] = 25
    ambiguous["latency_ms"] = 100000
    summary = summarize([good, missed, rejected, false_answer, ambiguous])
    assert summary["scored"] == 4
    assert summary["ambiguous"] == 1
    assert summary["mean_latency_ms"] == 25
    assert summary["no_answer_precision"] == summary["no_answer_recall"] == 0.5
    assert summary["exact_match"] == summary["token_f1"] == 0.5
    assert summary["page_recall@3"] == 1
    assert engine.retriever.retrieve.call_count == 2


def test_undefined_rates(item, engine):
    summary = summarize([score_question(engine, item)])
    assert summary["no_answer_precision"] is None
    assert summary["no_answer_recall"] is None
    assert summarize([])["page_recall@1"] is None


def test_evaluate_reuses_engine_and_supports_original_format(tmp_path, item, engine):
    path = tmp_path / "evaluation.json"
    del item["document"]
    path.write_text(json.dumps([item, dict(item, id="q2"), dict(item, id="q3", document="b.pdf")]))
    with patch("maintenance_lens.evaluation.QAEngine", return_value=engine) as constructor:
        report = evaluate(path)
    assert constructor.call_count == 2
    assert report["results"][0]["document"] == "centrifugal_pump_manual.pdf"
    assert report["summary"]["scored"] == 3
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("changes", [{}, {"id": "q2", "answers": []}, {"id": "q2", "page_number": 0}])
def test_invalid_annotations(tmp_path, item, changes):
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps([item, dict(item, **changes)]))
    with pytest.raises(ValueError):
        evaluate(path)


def test_reference_passages_match_pdf_pages():
    data = Path(__file__).resolve().parents[1] / "data"
    items = json.loads((data / "evaluation.json").read_text())
    manuals = {name: load_pdf(data / "manuals" / name) for name in {q["document"] for q in items}}
    for q in items:
        if q["has_answer"]:
            page = manuals[q["document"]][q["page_number"] - 1]
            text = " ".join(page["text"].split())
            assert q["evidence"] in text, q["id"]
            assert any(answer in q["evidence"] for answer in q["answers"]), q["id"]
        else:
            assert q["category"] in {"unanswerable", "ambiguous"}
            assert q["page_number"] is None and not q["answers"]
