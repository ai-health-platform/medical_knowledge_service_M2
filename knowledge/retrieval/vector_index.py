"""ROLE : Index FAISS (produit scalaire sur vecteurs normalisés) : build, search, save/load.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import numpy as np

try:
    import faiss  # type: ignore
except ImportError:  # recours : produit scalaire numpy
    faiss = None


class VectorIndex:
    """Index vectoriel par produit scalaire sur vecteurs normalisés (FAISS si disponible)."""

    def __init__(self):
        self.matrix = None
        self.index = None

    @property
    def backend(self):
        return "faiss" if self.index is not None else "numpy"

    def build(self, matrix):
        self.matrix = np.ascontiguousarray(matrix, dtype="float32")
        self.index = None
        if faiss is not None and len(self.matrix):
            self.index = faiss.IndexFlatIP(self.matrix.shape[1])
            self.index.add(self.matrix)
        return self

    def search(self, vector, k):
        """Retourne [(index_document, score)] triés par score décroissant."""
        if self.matrix is None or not len(self.matrix):
            return []
        k = min(k, len(self.matrix))
        query = np.ascontiguousarray(vector.reshape(1, -1), dtype="float32")
        if self.index is not None:
            scores, ids = self.index.search(query, k)
            pairs = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        else:
            scores = self.matrix @ query[0]
            pairs = [(int(i), float(scores[i])) for i in range(len(scores))]
        pairs.sort(key=lambda x: (-x[1], x[0]))
        return pairs[:k]