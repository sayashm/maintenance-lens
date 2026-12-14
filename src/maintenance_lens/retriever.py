from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class TfidfRetriever:
    """Index word-level TF-IDF features for one manual."""
    
    def __init__(self, chunks: list[dict]):
        """Fit the vocabulary and store one sparse vector per chunk."""
        self.chunks = chunks
        self.text = [chunk["text"] for chunk in chunks]
        self.vectorizer = TfidfVectorizer()
        self.chunk_matrix = self.vectorizer.fit_transform(self.text)
        
    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict]:

        """Rank positive lexical matches and preserve their source metadata."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query_vector = self.vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector,
            self.chunk_matrix,
        ).flatten()

        top_k_indices = scores.argsort()[::-1][:top_k]

        retrieved = [
            {
                **self.chunks[index],
                "score": float(scores[index]),
            }
            for index in top_k_indices
            if scores[index] > 0
        ]

        return retrieved
