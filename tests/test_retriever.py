import pytest
from maintenance_lens.retriever import TfidfRetriever


@pytest.fixture
def chunks():
    return [
        {
            "chunk_id": 40,
            "page_number": 1,
            "text": "pump pressure",
        },
        {
            "chunk_id": 10,
            "page_number": 2,
            "text": "motor temperature",
        },
        {
            "chunk_id": 90,
            "page_number": 3,
            "text": "pump vibration",
        },
    ]


@pytest.fixture
def retriever(chunks):
    return TfidfRetriever(chunks)


def test_chunk_matrix_shape(retriever):
    assert retriever.chunk_matrix.shape == (3, 5)


def test_empty_chunks():
    with pytest.raises(ValueError):
        TfidfRetriever([])


def test_retrieve_ranking(retriever):
    results = retriever.retrieve("pump vibration", top_k=2)

    assert [r["chunk_id"] for r in results] == [90, 40]
    assert results[0]["score"] > results[1]["score"]
    assert results[0]["score"] == pytest.approx(1.0)


def test_retrieve_top_k(retriever):
    results = retriever.retrieve("pump vibration", top_k=1)

    assert len(results) == 1
    assert results[0]["chunk_id"] == 90


def test_retrieve_metadata(retriever):
    result = retriever.retrieve("pump vibration")[0]

    assert result["chunk_id"] == 90
    assert result["page_number"] == 3
    assert result["text"] == "pump vibration"
    assert isinstance(result["score"], float)


def test_retrieve_no_match(retriever):
    assert retriever.retrieve("banana") == []


def test_retrieve_excludes_zero_scores(retriever):
    results = retriever.retrieve("pump vibration", top_k=10)

    assert len(results) == 2
    assert all(r["score"] > 0 for r in results)


def test_retrieve_does_not_modify_chunks(retriever):
    retriever.retrieve("pump vibration")

    assert all(
        "score" not in chunk
        for chunk in retriever.chunks
    )


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query(retriever, query):
    with pytest.raises(ValueError):
        retriever.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError):
        retriever.retrieve("pump", top_k=top_k)