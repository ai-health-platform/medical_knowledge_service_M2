"""ROLE : Interface Embedder + deux backends : `hashing` (déterministe, hors ligne, pour tests et CI) et `sbert` (modèle multilingue, DV-12). Choix par EMBEDDING_BACKEND.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import hashlib

import numpy as np

from knowledge.retrieval.text import tokenize


class HashingEmbedder:
    """Plongements déterministes hors ligne (tests, CI) : mots et trigrammes de caractères
    hachés dans un vecteur normalisé. Le backend `sbert` (modèle multilingue) est prévu (DV-12)."""

    def __init__(self, dim=256):
        self.dim = dim

    def _features(self, text):
        features = list(tokenize(text))
        for token in tokenize(text):
            padded = "#" + token + "#"
            features.extend(padded[i:i + 3] for i in range(len(padded) - 2))
        return features

    def embed(self, text):
        vec = np.zeros(self.dim, dtype="float32")
        for feature in self._features(text):
            digest = hashlib.md5(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[index] += sign
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_many(self, texts):
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return np.vstack([self.embed(t) for t in texts]).astype("float32")