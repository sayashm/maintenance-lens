import pytest
from maintenance_lens.metrics import (
    exact_match, max_token_f1, normalize_answer, page_recall_at_k, token_f1,
)




@pytest.mark.parametrize(
    "text, expected",
    [
        ("HELLO World!", "hello world"),
        ("The pump", "pump"),
        ("Every  500 Hours.", "every 500 hours"),
        ("An electric motor", "electric motor"),
        ("NM-S240", "nms240"),
        ("", ""),
        ("   ", ""),
        ("thermal", "thermal"),
    ],
)
def test_normalize_answer(text, expected):
    assert normalize_answer(text) == expected
    
    


@pytest.mark.parametrize(
    "prediction, answers, expected",
    [
        ("500 hours", ["500 hours"], 1),
        ("500 HOURS!", ["500 hours"], 1),
        ("250 hours", ["500 hours"], 0),
        (
            "every 500 hours",
            ["500 hours", "every 500 hours"],
            1,
        ),
        ("", [], 1),
        ("500 hours", [], 0),
        ("", ["500 hours"], 0),
        ("The motor", ["motor"], 1),
    ],
)
def test_exact_match(prediction, answers, expected):
    assert exact_match(prediction, answers) == expected
    
    
    


@pytest.mark.parametrize(
    "prediction, ground_truth, expected",
    [
        ("500 hours", "500 hours", 1.0),
        ("500 HOURS!", "500 hours", 1.0),
        ("motor", "pump", 0.0),
        ("every 500 hours", "500 operating hours", 2/3),
        ("500 hours", "every 500 hours", 0.8),
        ("pump pump motor", "pump motor", 0.8),
        ("", "", 1.0),
        ("", "pump", 0.0),
        ("pump", "", 0.0),
        ("The motor", "motor", 1.0),
    ],
)


def test_token_f1(prediction, ground_truth, expected):
    assert token_f1(
        prediction, ground_truth
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "prediction, answers, expected",
    [
        ("500 hours", ["500 hours"], 1.0),
        ("500 hours", ["every 500 hours"], 0.8),
        ("500 hours", ["every 500 hours", "500 hours"], 1.0),
        ("motor", ["pump", "valve"], 0.0),
        ("", [], 1.0),
        ("pump", [], 0.0),
        ("", ["pump"], 0.0),
    ],
)
def test_max_token_f1(prediction, answers, expected):
    assert max_token_f1(
        prediction, answers
    ) == pytest.approx(expected)

@pytest.mark.parametrize("value, other", [("7.5 kW", "75 kW"), ("-5", "5"), (".5", "5")])
def test_distinct_numeric_answers(value, other):
    assert exact_match(value, [other]) == 0


@pytest.mark.parametrize(
    "pages, references, k, expected",
    [
        ([3, 1], [3], 1, 1.0),
        ([1, 3], [3], 1, 0.0),
        ([1, 1, 3], [1, 3], 2, 0.5),
        ([1, 1, 3], [1, 3, 3], 5, 1.0),
        ([], [1], 3, 0.0),
    ],
)
def test_page_recall(pages, references, k, expected):
    chunks = [{"page_number": page} for page in pages]
    assert page_recall_at_k(chunks, references, k) == pytest.approx(expected)


@pytest.mark.parametrize("pages, k", [([], 3), ([1], 0), ([1], -1)])
def test_invalid_page_recall(pages, k):
    with pytest.raises(ValueError):
        page_recall_at_k([], pages, k)
