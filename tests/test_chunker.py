import pytest
from maintenance_lens.chunker import chunk_text, chunk_document

@pytest.mark.parametrize(
    "text, chunk_size, overlap, expected",
    [
        ("A B C D E F G H I J", 4, 1,
         ["A B C D", "D E F G", "G H I J"]),

        ("A B", 4, 1, ["A B"]),

        ("", 4, 1, []),

        ("A B C D E F", 3, 0,
         ["A B C", "D E F"]),

        ("A B C D E", 4, 1,
         ["A B C D", "D E"]),

        ("A B C D", 4, 1, ["A B C D"]),

        ("   \n  ", 4, 1, []),
    ],
)
def test_chunk_text(text, chunk_size, overlap, expected):
    assert chunk_text(text, chunk_size, overlap) == expected


@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (0, 0),
        (-1, 0),
        (4, -1),
        (4, 4),
        (4, 5),
    ],
)
def test_invalid_chunk_parameters(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("A B C D", chunk_size, overlap)
        
def test_chunk_document():
    pages = [
        {"page_number": 1, "text": "A B C D E F"},
        {"page_number": 2, "text": "G H I J"},
    ]

    assert chunk_document(pages, 4, 1) == [
        {"chunk_id": 0, "page_number": 1, "text": "A B C D"},
        {"chunk_id": 1, "page_number": 1, "text": "D E F"},
        {"chunk_id": 2, "page_number": 2, "text": "G H I J"},
    ]


def test_chunk_document_empty():
    assert chunk_document([]) == []


def test_chunk_document_blank_page():
    pages = [
        {"page_number": 1, "text": ""},
        {"page_number": 2, "text": "A B C"},
    ]

    assert chunk_document(pages, 4, 1) == [
        {"chunk_id": 0, "page_number": 2, "text": "A B C"},
    ]