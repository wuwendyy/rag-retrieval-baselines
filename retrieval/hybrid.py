# retrieval/hybrid.py
from rank_bm25 import BM25Okapi
import numpy as np
import torch
import torch.nn.functional as F
from .utils import split_sentences
from .dense_backend import embed_sentences 


def hybrid_retrieve(
    question,
    context,
    model_name="all-MiniLM-L6-v2",
    bm25_top_k=5,
    threshold=0.2
):
    sentences = split_sentences(context)
    if not sentences:
        return ""

    # BM25 stage 
    tokenized = [s.split() for s in sentences]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(question.split())

    # Top BM25 candidates
    top_idx = np.argsort(bm25_scores)[::-1][:bm25_top_k]
    candidates = [sentences[i] for i in top_idx]

    q_emb = embed_sentences(model_name, [question], show_progress=True)
    c_emb = embed_sentences(model_name, candidates, show_progress=True)

    scores = F.cosine_similarity(q_emb, c_emb)

    best_idx = int(torch.argmax(scores))
    best_score = float(scores[best_idx])

    if best_score < threshold:
        return ""

    return candidates[best_idx]
