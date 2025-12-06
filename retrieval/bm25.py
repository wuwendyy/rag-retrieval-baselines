# retrieval/bm25.py
from rank_bm25 import BM25Okapi
import numpy as np
from .utils import split_sentences

def bm25_retrieve(question, context, threshold=2.0):
    sentences = split_sentences(context)
    if not sentences:
        return ""

    tokenized = [s.split() for s in sentences]
    bm25 = BM25Okapi(tokenized)

    scores = bm25.get_scores(question.split())
    best_idx = int(np.argmax(scores))
    best_score = scores[best_idx]

    if best_score < threshold:
        return ""

    return sentences[best_idx]
