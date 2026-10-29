"""ROLE : Façade hybride : search(query, k) → passages classés avec scores BM25, FAISS et RRF.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
from knowledge.retrieval.bm25 import BM25
from knowledge.retrieval.embeddings import HashingEmbedder
from knowledge.retrieval.fusion import rrf
from knowledge.retrieval.text import tokenize
from knowledge.retrieval.vector_index import VectorIndex


class HybridSearch:
    """Façade hybride : BM25 et recherche vectorielle en parallèle, fusion RRF."""

    def __init__(self, embedder=None, min_vector_score=0.3):
        self.embedder = embedder or HashingEmbedder()
        self.min_vector_score = min_vector_score
        self.bm25 = BM25()
        self.vectors = VectorIndex()
        self.texts = []

    def build(self, texts):
        self.texts = list(texts)
        self.bm25.build([tokenize(t) for t in self.texts])
        self.vectors.build(self.embedder.embed_many(self.texts))
        return self

    def _lists(self, query, k):
        lexical = self.bm25.search(tokenize(query), k)
        semantic = [(d, s) for d, s in self.vectors.search(self.embedder.embed(query), k)
                    if s >= self.min_vector_score]
        return lexical, semantic

    def search(self, query, k):
        """Retourne [{"id", "rrf", "bm25_rank", "vector_rank"}] classés par score RRF."""
        lexical, semantic = self._lists(query, k)
        lex_rank = {doc: r for r, (doc, _) in enumerate(lexical, start=1)}
        vec_rank = {doc: r for r, (doc, _) in enumerate(semantic, start=1)}
        fused = rrf([[d for d, _ in lexical], [d for d, _ in semantic]])
        return [
            {"id": doc, "rrf": score, "bm25_rank": lex_rank.get(doc), "vector_rank": vec_rank.get(doc)}
            for doc, score in fused[:k]
        ]

    def search_bm25(self, query, k):
        return [doc for doc, _ in self.bm25.search(tokenize(query), k)]

    def search_vector(self, query, k):
        return [doc for doc, s in self.vectors.search(self.embedder.embed(query), k)
                if s >= self.min_vector_score]