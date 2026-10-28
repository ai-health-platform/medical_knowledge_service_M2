"""ROLE : Index lexical BM25 (k1, b configurables) : build(passages), search(query, k) → [(id, score)] ; sérialisable.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import math
from collections import Counter


class BM25:
    """Index lexical BM25 (k1 et b configurables)."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = []
        self.doc_len = []
        self.avg_len = 0.0
        self.df = Counter()
        self.tf = []

    def build(self, docs):
        """docs : liste de listes de tokens."""
        self.docs = docs
        self.doc_len = [len(d) for d in docs]
        self.avg_len = (sum(self.doc_len) / len(docs)) if docs else 0.0
        self.tf = [Counter(d) for d in docs]
        self.df = Counter()
        for counter in self.tf:
            for term in counter:
                self.df[term] += 1
        return self

    def _idf(self, term):
        n = len(self.docs)
        df = self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(self, query_tokens, index):
        total = 0.0
        tf = self.tf[index]
        length = self.doc_len[index]
        for term in set(query_tokens):
            f = tf.get(term, 0)
            if f == 0:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1.0))
            total += self._idf(term) * f * (self.k1 + 1) / denom
        return total

    def search(self, query_tokens, k):
        """Retourne [(index_document, score)] triés, scores > 0 seulement."""
        scored = [(i, self.score(query_tokens, i)) for i in range(len(self.docs))]
        scored = [(i, s) for i, s in scored if s > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]