# evaluation/metrics.py
import string
import re

def normalize(text):
    """Basic normalization used for EM/F1."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()

def exact_match(pred, gold):
    return normalize(pred) == normalize(gold)

def f1_score(pred, gold):
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()

    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0

    common = set(pred_tokens) & set(gold_tokens)
    num_common = sum(min(pred_tokens.count(w), gold_tokens.count(w)) for w in common)

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)
