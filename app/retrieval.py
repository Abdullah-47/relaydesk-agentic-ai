"""Small, reproducible vector retrieval; optional FAISS index, no external embeddings required."""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import ROOT


class KnowledgeBase:
    def __init__(self, path: Path = ROOT / "data" / "policies.json", use_faiss=False):
        self.docs = json.loads(path.read_text(encoding="utf-8"))
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.matrix = np.asarray(self.vectorizer.fit_transform([
            d["title"] + " " + d["text"] for d in self.docs
        ]).todense(), dtype=np.float32)
        self.index = None
        if use_faiss:
            import faiss
            self.index = faiss.IndexFlatIP(self.matrix.shape[1])
            self.index.add(self.matrix)

    def search(self, query, k=2, min_score=0.06):
        vector = np.asarray(self.vectorizer.transform([query]).todense(), dtype=np.float32)
        k = min(k, len(self.docs))
        if self.index is not None:
            scores, indices = self.index.search(vector, k)
            pairs = zip(indices[0], scores[0])
        else:
            scores = (self.matrix @ vector[0])
            pairs = [(i, scores[i]) for i in np.argsort(-scores)[:k]]
        return [{**self.docs[int(i)], "score": round(float(score), 3)}
                for i, score in pairs if i >= 0 and score >= min_score]
