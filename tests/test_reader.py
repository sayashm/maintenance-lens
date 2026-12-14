from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from maintenance_lens.reader import QAReader


@pytest.fixture
def reader():
    with patch("maintenance_lens.reader.AutoTokenizer.from_pretrained"), patch(
        "maintenance_lens.reader.AutoModelForQuestionAnswering.from_pretrained"
    ):
        return QAReader()


@pytest.fixture
def encoded():
    # CLS, question, SEP, two context tokens, SEP.
    return {
        "input_ids": torch.arange(6)[None, :],
        "attention_mask": torch.ones(1, 6),
        "token_type_ids": torch.tensor([[0, 0, 0, 1, 1, 1]]),
        "offset_mapping": torch.tensor([[(0, 0), (0, 3), (0, 0), (0, 3), (4, 9), (0, 0)]]),
    }


@pytest.fixture
def outputs():
    return SimpleNamespace(
        start_logits=torch.tensor([[2., 99, 99, 5, 0, 99]]),
        end_logits=torch.tensor([[2., 99, 99, 0, 6, 99]]),
    )


def test_encode_and_predict(reader, encoded):
    reader.tokenizer.return_value = encoded
    result = reader.encode("When?", "500 hours")
    reader.tokenizer.assert_called_once_with(
        "When?", "500 hours", return_tensors="pt", truncation="only_second",
        max_length=512, return_offsets_mapping=True,
    )
    assert reader.predict(result) is reader.model.return_value
    reader.model.assert_called_once_with(**{k: v for k, v in encoded.items() if k != "offset_mapping"})
    reader.model.eval.assert_called_once()


def test_span_selection_and_offsets(reader, encoded, outputs):
    assert reader.select_span(encoded, outputs) == (3, 4, 11)
    assert reader.select_span(encoded, outputs, max_answer_length=1) == (4, 4, 6)
    assert reader.extract_span("500 hours", encoded, 3, 4) == "500 hours"


@pytest.mark.parametrize("threshold, answer", [(6, "500 hours"), (7, ""), (8, "")])
def test_answer_threshold(reader, encoded, outputs, threshold, answer):
    reader.encode = Mock(return_value=encoded)
    reader.predict = Mock(return_value=outputs)
    assert reader.answer_context("When?", "500 hours", threshold) == {
        "answer": answer, "has_answer": bool(answer), "score_margin": 7,
    }


def test_empty_context(reader, encoded, outputs):
    encoded["offset_mapping"].zero_()
    reader.encode = Mock(return_value=encoded)
    reader.predict = Mock(return_value=outputs)
    assert reader.answer_context("When?", "") == {
        "answer": "", "has_answer": False, "score_margin": None,
    }
