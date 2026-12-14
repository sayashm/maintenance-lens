def chunk_text(
    text: str,
    chunk_size: int = 150,
    overlap: int = 30,
) -> list[str]:
    """Split text into overlapping word-based chunks."""
    
    if chunk_size <=0:
        raise ValueError("chunk_size must be positive.")
    
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1.")
    
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
    
        if end >= len(words):
            break
    
    return chunks


def chunk_document(
    pages: list[dict],
    chunk_size: int = 150,
    overlap: int = 30,
) -> list[dict]:
    
    """Split each page separately and assign document-wide, zero-based chunk IDs."""
    doc_chunks = []
    
    for page in pages:
        chunks = chunk_text(
            text = page['text'],
            chunk_size= chunk_size,
            overlap= overlap
        )
        for chunk in chunks:
            doc_chunks.append({
                "chunk_id" : len(doc_chunks),
                "page_number" : page['page_number'],
                "text" : chunk
            })
            
    return doc_chunks
