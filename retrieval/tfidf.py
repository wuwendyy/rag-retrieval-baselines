# retrieval/tfidf.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .utils import split_sentences


def tfidf_retrieve(question, context, threshold=0.0):
    """
    Uses sklearn's TfidfVectorizer to identify the answer sentence whose
    TF-IDF representation is closest to that of the question.
    """
    sentences = split_sentences(context)
    if not sentences:
        return ""

    corpus = [question] + sentences

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    q_vec = tfidf_matrix[0:1]      # shape (1, D)
    s_vecs = tfidf_matrix[1:]      # shape (N, D)
    
    sims = cosine_similarity(q_vec, s_vecs)[0]  # shape (N,)

    best_idx = sims.argmax()
    best_score = float(sims[best_idx])

    if best_score < threshold:
        return ""

    return sentences[best_idx]
