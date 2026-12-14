"""Evaluate the TF-IDF pipeline on annotated PDF questions."""

import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from maintenance_lens.engine import QAEngine
from maintenance_lens.metrics import exact_match, max_token_f1, page_recall_at_k


def reference_pages(item: dict) -> list[int]:
    """Accept the original single-page format and multi-page annotations."""
    if "page_numbers" in item:
        return item["page_numbers"]
    page = item.get("page_number")
    return [] if page is None else [page]


def score_question(engine: QAEngine, item: dict) -> dict:
    """Time one default ask call and measure retrieval separately at three depths."""
    question = item["question"]
    start = perf_counter()
    result = engine.ask(question)
    latency_ms = (perf_counter() - start) * 1000
    row = {
        "id": item["id"],
        "document": item["document"],
        "category": item["category"],
        "prediction": result["answer"],
        "page": result["page_number"],
        "abstained": not result["has_answer"],
        "latency_ms": latency_ms,
    }
    if item["category"] == "ambiguous":
        return row

    row["answerable"] = item["has_answer"]
    if not item["has_answer"]:
        # An emitted punctuation-only answer is still a false positive.
        row["exact_match"] = row["token_f1"] = int(row["abstained"])
        return row

    pages = reference_pages(item)
    retrieved = engine.retriever.retrieve(question, top_k=5)
    row["retrieved_pages"] = [chunk["page_number"] for chunk in retrieved]
    for k in (1, 3, 5):
        row[f"page_recall@{k}"] = page_recall_at_k(retrieved, pages, k)
    row["exact_match"] = exact_match(result["answer"], item["answers"])
    row["token_f1"] = max_token_f1(result["answer"], item["answers"])
    return row


def summarize(rows: list[dict]) -> dict:
    """Macro-average per question. Undefined rates are represented by JSON null."""
    scored = [row for row in rows if row["category"] != "ambiguous"]
    positives = [row for row in scored if row["answerable"]]
    negatives = [row for row in scored if not row["answerable"]]
    abstentions = sum(row["abstained"] for row in scored)
    correct = sum(row["abstained"] for row in negatives)
    return {
        "questions": len(rows),
        "scored": len(scored),
        "answerable": len(positives),
        "unanswerable": len(negatives),
        "ambiguous": len(rows) - len(scored),
        **{metric: mean(r[metric] for r in positives) if positives else None
           for metric in ("page_recall@1", "page_recall@3", "page_recall@5")},
        "exact_match": mean(r["exact_match"] for r in scored) if scored else None,
        "token_f1": mean(r["token_f1"] for r in scored) if scored else None,
        "no_answer_precision": correct / abstentions if abstentions else None,
        "no_answer_recall": correct / len(negatives) if negatives else None,
        "mean_latency_ms": mean(r["latency_ms"] for r in scored) if scored else None,
    }


def evaluate(dataset: Path) -> dict:
    """Read questions, reuse one engine per manual and return JSON-ready diagnostics."""
    items = json.loads(dataset.read_text(encoding="utf-8"))
    by_document = {}
    seen = set()
    for item in items:
        if item["id"] in seen:
            raise ValueError(f"Duplicate question ID: {item['id']}")
        seen.add(item["id"])
        # The original eight questions predate explicit document annotations.
        document = item.setdefault("document", "centrifugal_pump_manual.pdf")
        pages = reference_pages(item)
        if (item["has_answer"] != bool(item["answers"])
                or item["has_answer"] != bool(pages)
                or any(type(page) is not int or page < 1 for page in pages)):
            raise ValueError(f"Inconsistent labels: {item['id']}")
        by_document.setdefault(document, []).append(item)

    rows = []
    for document, questions in by_document.items():
        engine = QAEngine(str(dataset.parent / "manuals" / document))
        for item in questions:
            rows.append(score_question(engine, item))
    return {"summary": summarize(rows), "results": rows}


if __name__ == "__main__":
    print(json.dumps(evaluate(Path("data/evaluation.json")), indent=2))
