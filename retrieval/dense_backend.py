# retrieval/dense_backend.py
from sentence_transformers import SentenceTransformer
import torch

_MODEL_CACHE = {}

def get_dense_model(model_name):
    if model_name not in _MODEL_CACHE:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Dense Model {model_name} on {device}")
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device=device)
    return _MODEL_CACHE[model_name]

def embed_sentences(model_name, sentences, show_progress=False, timing=False):
    model = get_dense_model(model_name)

    if timing:
        import time
        start = time.time()

    emb = model.encode(
        sentences,
        convert_to_tensor=True,
        show_progress_bar=show_progress
    )

    if timing:
        end = time.time()
        print(f"[{model_name}] embed_sentences: {len(sentences)} items in {end-start:.4f}s (device={emb.device})")

    return emb

