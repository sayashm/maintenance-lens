from string import punctuation
import re
from collections import Counter

def normalize_answer(text: str) -> str:
    """Normalize text for answer evaluation."""
    
    # Keep decimal points and leading signs, but strip identifier hyphens.
    text = re.sub(r"(?<!\d)\.(?=\d)", "0.", text.lower())
    text = re.sub(r"\.(?!\d)|(?<=\w)[+-]|[+-](?!\d)", "", text)
    removable = "".join(symbol for symbol in punctuation if symbol not in ".+-")
    clean_text = text.translate(str.maketrans("", "", removable))
    clean_text = re.sub(r"\b(?:a|an|the)\b", "", clean_text)
    return " ".join(clean_text.split())

def exact_match(
    prediction: str,
    answers: list[str]
) -> int:
    """Return 1 if the prediction matches an accepted answer."""
    
    prediction = normalize_answer(prediction)
    
    if not answers:
        return int(prediction == "")
    
    return int(any(
        prediction == normalize_answer(answer)
        for answer in answers
    ))
    

def token_f1(
    prediction: str,
    ground_truth: str,
) -> float:
    """Calculate token-level F1 between two answers."""

    prediction = normalize_answer(prediction).split()
    ground_truth = normalize_answer(ground_truth).split()

    if not prediction or not ground_truth:
        return float(prediction == ground_truth)

    common = Counter(prediction) & Counter(ground_truth)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0
    
    precision = num_common / len(prediction)
    recall = num_common / len(ground_truth)

    return 2 * precision * recall / (precision + recall)

def max_token_f1(
    prediction: str,
    answers: list[str],
) -> float:
    """Return the highest token-level F1 across accepted answers."""

    if not answers:
        return token_f1(prediction, "")

    return max(
        token_f1(prediction, answer)
        for answer in answers
    )
    
def page_recall_at_k(
    retrieved: list[dict],
    relevant_ids: list[int],
    k: int,
) -> float:
    """Compute the fraction of unique reference pages in the first k chunks.

    Repeated pages occupy ranks but count once. Exclude questions without
    reference pages from retrieval averages before calling this function.
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("At least one reference page is required.")
    found = {chunk["page_number"] for chunk in retrieved[:k]}
    return len(found & relevant) / len(relevant)
