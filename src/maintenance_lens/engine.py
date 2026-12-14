from maintenance_lens.document_loader import load_pdf
from maintenance_lens.chunker import chunk_document
from maintenance_lens.retriever import TfidfRetriever
from maintenance_lens.reader import QAReader



class QAEngine:
    """Retrieve passages from one PDF and extract a cited answer."""
    
    def __init__(self, file_path: str):
        """Load the manual and index its chunks with TF-IDF."""
        self.pages = load_pdf(file_path= file_path)
        self.chunks = chunk_document(self.pages)
        self.retriever = TfidfRetriever(self.chunks)
        self.reader = QAReader()
        
    
    def ask(
        self,
        question: str,
        top_k: int = 3,
        threshold: float = 0.0,
    ) -> dict:

        """Return the accepted span with the highest reader margin and its source."""
        retrieved = self.retriever.retrieve(
            question, top_k=top_k
        )

        best_answer = None
        best_score = float("-inf")

        for ret in retrieved:

            result = self.reader.answer_context(
                question=question,
                context=ret["text"],
                threshold=threshold,
            )

            if not result["has_answer"]:
                continue

            if result["score_margin"] > best_score:

                best_score = result["score_margin"]

                best_answer = {
                    **result,
                    "chunk_id": ret["chunk_id"],
                    "page_number": ret["page_number"],
                    "source": ret["text"],
                    "retrieval_score": ret["score"],
                }

        if best_answer is None:
            return {
                "answer": "",
                "has_answer": False,
                "score_margin": None,
                "chunk_id": None,
                "page_number": None,
                "source": None,
                "retrieval_score": None,
            }

        return best_answer
