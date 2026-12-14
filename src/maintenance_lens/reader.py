import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

class QAReader:
    """Extract answer spans with a SQuAD2-style question-answering model."""
    
    def __init__(
        self,
        model_name = "deepset/minilm-uncased-squad2"
    ):
        """Load the tokenizer and set the model to evaluation mode."""
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()
        
    def encode(self, question:str, context: str):
        """Tokenize the pair and retain context character offsets for extraction."""
        return self.tokenizer(
            question,
            context,
            return_tensors="pt",
            truncation="only_second",
            max_length = 512,
            return_offsets_mapping=True,
        )
        
    def predict(self, encoded):
        """Compute start and end logits without recording gradients."""
        with torch.inference_mode():
            outputs = self.model(
                                 input_ids=encoded["input_ids"],
                                 attention_mask=encoded["attention_mask"],
                                 token_type_ids=encoded["token_type_ids"]
                                 )
        return outputs
    
    def select_span(
        self,
        encoded,
        outputs,
        max_answer_length: int = 30,
    ) -> tuple[int, int, float] | None:

        """Choose the highest-scoring ordered context span within the length limit."""
        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]

        token_types = encoded["token_type_ids"][0]
        offsets = encoded["offset_mapping"][0]

        # Identify valid context tokens
        valid = (
            (token_types == 1)
            & (offsets[:, 1] > offsets[:, 0])
        )

        # Calculate all possible scores
        scores = start_logits[:, None] + end_logits[None, :]

        # Create index arrays
        indices = torch.arange(
            len(start_logits),
            device=start_logits.device,
        )

        start = indices[:, None]
        end = indices[None, :]

        # Create validity mask
        mask = (
            valid[:, None]
            & valid[None, :]
            & (end >= start)
            & (end - start + 1 <= max_answer_length)
        )

        if not mask.any():
            return None

        # Remove invalid combinations
        scores = scores.masked_fill(~mask, float("-inf"))

        # Find the best combination
        best_index = scores.argmax().item()

        start_index = best_index // scores.shape[1]
        end_index = best_index % scores.shape[1]

        best_score = scores[start_index, end_index].item()

        return start_index, end_index, best_score
    
    def extract_span(
        self,
        context: str,
        encoded,
        start_index: int,
        end_index: int
    ) -> str:
        """Slice the original context using inclusive token indices."""
        start_char = encoded["offset_mapping"][0, start_index, 0].item()
        end_char = encoded["offset_mapping"][0, end_index, 1].item()
        
        return context[start_char: end_char]
    
    def answer_context(
        self,
        question: str,
        context: str,
        threshold: float = 0.0,
    ) -> dict:

        """Accept a span when its score exceeds the CLS null score by the threshold."""
        encoded = self.encode(question, context)
        outputs = self.predict(encoded)

        best_span = self.select_span(encoded, outputs)

        if best_span is None:
            return {
                "answer": "",
                "has_answer": False,
                "score_margin": None,
            }

        start_index, end_index, best_score = best_span

        null_score = (
            outputs.start_logits[0, 0]
            + outputs.end_logits[0, 0]
        ).item()

        score_margin = best_score - null_score

        has_answer = score_margin > threshold

        answer = (
            self.extract_span(
                context, encoded, start_index, end_index
            )
            if has_answer else ""
        )

        return {
            "answer": answer,
            "has_answer": has_answer,
            "score_margin": score_margin,
        }
