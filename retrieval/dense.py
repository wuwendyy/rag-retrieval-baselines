# retrieval/dense.py
import torch
import torch.nn.functional as F
from .utils import split_sentences
from .dense_backend import embed_sentences 
import time


def dense_retrieve(question, context, model_name="all-MiniLM-L6-v2", threshold=0.2):

    sentences = split_sentences(context)
    if not sentences:
        return ""

    start_q = time.time()
    q_emb = embed_sentences(model_name, [question], show_progress=False, timing=False)
    end_q = time.time()

    start_s = time.time()
    s_emb = embed_sentences(model_name, sentences, show_progress=True, timing=False)
    end_s = time.time()
    
    print(f"[{model_name}] Encoded question in {end_q - start_q:.4f}s")
    print(f"[{model_name}] Encoded {len(sentences)} sentences in {end_s - start_s:.4f}s "
          f"({len(sentences) / (end_s - start_s):.1f} sentences/sec, device={q_emb.device})")

    scores = F.cosine_similarity(q_emb, s_emb)

    best_idx = int(torch.argmax(scores))
    best_score = float(scores[best_idx])

    if best_score < threshold:
        return ""

    return sentences[best_idx]
